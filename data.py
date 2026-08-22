import os
from torch.utils.data import Dataset
import json
import numpy as np
import pandas as pd
import ipdb

def _cfg_get(obj, key, default=None):
    try:
        if obj is None:
            return default
        if isinstance(obj, dict):
            v = obj.get(key, default)
            return default if v is None else v
        if hasattr(obj, "get"):
            v = obj.get(key, default)
            return default if v is None else v
        return getattr(obj, key, default)
    except Exception:
        return default


class BaseDataset(Dataset):

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.args = cfg
        dataset_cfg = _cfg_get(cfg, "dataset", {})
        global_cfg = _cfg_get(cfg, "global", {})

        self.dataset = str(_cfg_get(dataset_cfg, "name", _cfg_get(dataset_cfg, "dataset", "default")))
        self.max_his_len = int(_cfg_get(dataset_cfg, "max_his_len", 20))
        self.his_sep = str(_cfg_get(dataset_cfg, "his_sep", ", "))
        self.index_file = str(_cfg_get(dataset_cfg, "index_file", "_index.json"))
        self.add_prefix = bool(_cfg_get(dataset_cfg, "add_prefix", False))

        # test-time-only history truncation: keep last K items. -1 = no truncation.
        self.test_max_his_len = int(_cfg_get(dataset_cfg, "test_max_his_len", -1))
        # train-time history truncation: keep last K items. -1 = no truncation.
        self.train_max_his_len = int(_cfg_get(dataset_cfg, "train_max_his_len", -1))

        # Cross-attention routing: split history into early / recent segments.
        routing_cfg = _cfg_get(cfg, "routing", {})
        self.routing_enabled = bool(_cfg_get(routing_cfg, "enabled", False))
        self.routing_recent_len = int(_cfg_get(routing_cfg, "recent_history_len", 2))

        self.special_token_for_answer = _cfg_get(global_cfg, "special_token_for_answer", None)

        self.use_icl = getattr(cfg, "use_icl", False) or (getattr(cfg, "continual_method", "pure") == "icl")
        self.num_icl_examples = getattr(cfg, "num_icl_examples", 0)

        self.new_tokens = None
        self.allowed_tokens = None
        self.all_items = None

    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens

        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        if self.special_token_for_answer:
            self.new_tokens.append("|start_of_answer|")
        return self.new_tokens

    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)

    def get_codebook_statistics(self):
        code_set = [set() for _ in range(len(self.indices["0"]))] # e.g., identifier length = 4
        for index in self.indices.values():
            for idx, code in enumerate(index):
                code_set[idx].add(code)
        for index in range(len(self.indices["0"])):
            print(f"new token size {index}: {len(code_set[index])}")
        return [len(code_set[_]) for _ in range(4)]
    def get_all_items(self):
        if self.all_items is not None:
            return self.all_items
        self.all_items = set()
        for index in self.indices.values():
            self.all_items.add("".join(index))
        return self.all_items
    
    def get_warm_items(self):
        self.warm_items = set()
        warm_items = np.load(os.path.join(self.data_path, "warm_item.npy"), allow_pickle=True).tolist()
        for i_id in warm_items:
            self.warm_items.add("".join(self.indices[str(i_id)]))
        return self.warm_items

    def get_cold_items(self):
        self.cold_items = set()
        cold_items = np.load(os.path.join(self.data_path, "cold_item.npy"), allow_pickle=True).tolist()
        for i_id in cold_items:
            self.cold_items.add("".join(self.indices[str(i_id)]))
        return self.cold_items

    def get_prefix_allowed_tokens_fn(self, tokenizer):
        if self.allowed_tokens is None:
            self.allowed_tokens = {}
            for index in self.indices.values():
                for i, token in enumerate(index):
                    token_id = tokenizer(token)["input_ids"][0]
                    if i not in self.allowed_tokens.keys():
                        self.allowed_tokens[i] = set()
                    self.allowed_tokens[i].add(token_id)
            self.allowed_tokens[len(self.allowed_tokens.keys())] = set([tokenizer.eos_token_id])
        sep = [0]

        def prefix_allowed_tokens_fn(batch_id, sentence):
            sentence = sentence.tolist()
            reversed_sent = sentence[::-1]
            for i in range(len(reversed_sent)):
                if reversed_sent[i:i + len(sep)] == sep[::-1]:
                    return list(self.allowed_tokens[i])

        return prefix_allowed_tokens_fn

    def _process_data(self):

        raise NotImplementedError

    def slice_data(self, n_sample):
        self.inter_data = self.inter_data[:n_sample]



class SeqRecDataset(BaseDataset):
        
    def __init__(self, cfg, mode="train", sample_num=-1):
        super().__init__(cfg)

        dataset_cfg = _cfg_get(cfg, "dataset", {})
        data_path = str(_cfg_get(dataset_cfg, "data_path", ""))
        self.data_path = os.path.join(data_path, self.dataset)

        self.mode = mode
        self.prompt = "{history}"
        self.special_token_for_answer = None
        self.sample_num = sample_num

        self._load_data()
        self._remap_items()

        if self.mode == 'train':
            self.inter_data = self._process_train_data()
        elif self.mode == 'valid':
            self.inter_data = self._process_valid_data()
        elif self.mode == 'test':
            self.inter_data = self._process_test_data()
        elif self.mode == "test_warm":
            self.warm_items = self.get_warm_items()
            self.inter_data = self._process_test_warm_data()
        elif self.mode == "test_cold":
            self.cold_items = self.get_cold_items()
            self.inter_data = self._process_test_cold_data()
        else:
            raise NotImplementedError


    def _load_data(self):
        self.train_data = np.load(os.path.join(self.data_path, "training_dict.npy"), allow_pickle=True).item()
        self.valid_data = np.load(os.path.join(self.data_path, "validation_dict.npy"), allow_pickle=True).item()
        self.test_data = np.load(os.path.join(self.data_path, "testing_dict.npy"), allow_pickle=True).item()

        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)


    def _remap_items(self):

        self.remapped_train = dict()
        for uid, items in self.train_data.items():
            new_items = ["".join(self.indices[str(i)]) for i in items]
            self.remapped_train[uid] = new_items
        
        self.remapped_valid = dict()
        for uid, items in self.valid_data.items():
            new_items = ["".join(self.indices[str(i)]) for i in items] if len(items) else []
            self.remapped_valid[uid] = new_items

        self.remapped_test = dict()
        for uid, items in self.test_data.items():
            new_items = ["".join(self.indices[str(i)]) for i in items] if len(items) else []
            self.remapped_test[uid] = new_items

    def _process_train_data(self):

        inter_data = []
        for uid in self.remapped_train:
            items = self.remapped_train[uid]# input of each training sample
            if len(items)>1: # a training user should at least have two interactions
                if self.args.subseq:
                    for i in range(1, len(items)):
                        one_data = dict()
                        # one_data["user"] = uid
                        one_data["item"] = items[i]
                        history = items[:i]
                        if self.max_his_len > 0:
                            history = history[-self.max_his_len:]
                        if self.add_prefix:
                            history = [str(k+1) + ". " + item_idx for k, item_idx in enumerate(history)]
                        one_data["inters"] = self.prompt.format(history="".join(history)) 
                        inter_data.append(one_data)
                else:
                    one_data = dict()
                    one_data["item"] = items[-1]
                    history = items[:-1]
                    if self.max_his_len > 0:
                        history = history[-self.max_his_len:]
                    if self.add_prefix:
                        history = [str(k+1) + ". " + item_idx for k, item_idx in enumerate(history)]
                    one_data["inters"] = self.prompt.format(history="".join(history)) 
                    inter_data.append(one_data)
        return inter_data
    
    def _process_valid_data(self):

        inter_data = []
        for uid in self.remapped_valid:
            items = self.remapped_valid[uid]
            train_items = self.remapped_train[uid]
            if len(items):
                one_data = dict()
                # one_data["user"] = uid
                one_data["item"] = items[0]
                history = train_items
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
                one_data["inters"] = self.prompt.format(history="".join(history)) 
                inter_data.append(one_data)

        return inter_data

    def _process_test_data(self):

        inter_data = []
        for uid in self.remapped_test:
            items = self.remapped_test[uid]
            train_items = self.remapped_train[uid]
            valid_items = self.remapped_valid[uid]
            if len(items):
                one_data = dict()
                # one_data["user"] = uid
                one_data["item"] = items
                history = train_items + valid_items
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
                # one_data["inters"] = "".join(history) + self.special_token_for_answer
                # one_data["inters"] = self.prompt.format(dataset=self.dataset,history="".join(history)) + self.special_token_for_answer
                one_data["inters"] = self.prompt.format(history="".join(history)) 
                inter_data.append(one_data)

        if self.sample_num > 0:
            # all_inter_idx = range(len(inter_data))
            # sample_idx = np.random.choice(all_inter_idx, self.sample_num, replace=False)
            # inter_data = np.array(inter_data)[sample_idx].tolist()
            inter_data = inter_data[:self.sample_num]

        return inter_data
    

    def _process_test_warm_data(self):
        warm_cnt = 0
        inter_data = []
        for uid in self.remapped_test:
            items = self.remapped_test[uid]
            train_items = self.remapped_train[uid]
            valid_items = self.remapped_valid[uid]
            if len(items):
                one_data = dict()
                gold = []
                for item in items:
                    if item in self.warm_items:
                        gold.append(item)
                        warm_cnt += 1
                one_data["item"] = gold
                history = train_items + valid_items
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
                # one_data["inters"] = "".join(history) 
                # one_data["inters"] = self.prompt.format(dataset=self.dataset,history="".join(history)) + self.special_token_for_answer
                one_data["inters"] = self.prompt.format(history="".join(history)) 
                inter_data.append(one_data)

        if self.sample_num > 0:
            all_inter_idx = range(len(inter_data))
            sample_idx = np.random.choice(all_inter_idx, self.sample_num, replace=False)
            inter_data = np.array(inter_data)[sample_idx].tolist()
        print("warm interaction in test:", warm_cnt)
        return inter_data
    

    def _process_test_cold_data(self):
        inter_data = []
        cold_cnt = 0
        for uid in self.remapped_test:
            items = self.remapped_test[uid]
            train_items = self.remapped_train[uid]
            valid_items = self.remapped_valid[uid]
            if len(items):
                one_data = dict()
                gold = []
                for item in items:
                    if item in self.cold_items: #TODO
                        gold.append(item)
                        cold_cnt += 1
                one_data["item"] = gold
                history = train_items + valid_items
                if self.max_his_len > 0:
                    history = history[-self.max_his_len:]
                if self.add_prefix:
                    history = [str(k + 1) + ". " + item_idx for k, item_idx in enumerate(history)]
                # one_data["inters"] = "".join(history)
                # one_data["inters"] = self.prompt.format(dataset=self.dataset,history="".join(history)) + self.special_token_for_answer
                one_data["inters"] = self.prompt.format(history="".join(history)) 
                inter_data.append(one_data)

        if self.sample_num > 0:
            all_inter_idx = range(len(inter_data))
            sample_idx = np.random.choice(all_inter_idx, self.sample_num, replace=False)
            inter_data = np.array(inter_data)[sample_idx].tolist()
        print("cold interaction in test:", cold_cnt)
        return inter_data
    
    def set_prompt(self, prompt_id):
        self.prompt_id = prompt_id

    def __len__(self):
        return len(self.inter_data)

    def __getitem__(self, index):
        d = self.inter_data[index]
        return dict(input_ids=d["inters"], labels=d["item"], group_id=d.get("group_id", 4))
    
import os
import json
import re
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
class SeqRecDatasetCSV(BaseDataset):
    def __init__(self, cfg, mode="train", sample_num=-1, 
                 train_file=None, valid_file=None, test_file=None):
        super().__init__(cfg)

        dataset_cfg = _cfg_get(cfg, "dataset", {})

        self.data_path = str(_cfg_get(dataset_cfg, "data_path", ""))
        self.dataset = str(_cfg_get(dataset_cfg, "name", "default"))
        self.index_file = str(_cfg_get(dataset_cfg, "index_file", "_index.json"))

        self.mode = mode
        self.prompt = "{history}"
        self.special_token_for_answer = None
        self.sample_num = sample_num

        self.train_file = _cfg_get(dataset_cfg, "train_file", train_file)
        self.valid_file = _cfg_get(dataset_cfg, "valid_file", valid_file)
        self.test_file = _cfg_get(dataset_cfg, "test_file", test_file)

        self.test_group_id = self._infer_test_group_id()
        self.user_group_map = self._load_user_group_map()

        self._load_from_csv()
        self._remap_items()

        if self.mode == 'train':
            self.inter_data = self._process_train_data()
        elif self.mode == 'valid':
            self.inter_data = self._process_valid_data()
        elif self.mode == 'test':
            self.inter_data = self._process_test_data()
        elif self.mode == "test_warm":
            self.warm_items = self.get_warm_items()
            self.inter_data = self._process_test_warm_data()
        elif self.mode == "test_cold":
            self.cold_items = self.get_cold_items()
            self.inter_data = self._process_test_cold_data()
        else:
            raise NotImplementedError(f"Unsupported mode: {self.mode}")

    def _format_history_for_model(self, history_info):
        """Convert history_info into model input text with method-aware windowing."""
        history_codes = [h["code"] for h in history_info]
        cl_cfg = getattr(self.args, "continual", {})
        method = getattr(cl_cfg, "method", "pure") if cl_cfg else "pure"
        max_his_len = getattr(self.args, "max_his_len", 10)
        if method == "lsat":
            branch = getattr(cl_cfg, "lsat_branch", "short")
            window_mode = getattr(cl_cfg, "lsat_long_window_mode", "rolling_expand")
            if max_his_len > 0 and len(history_codes) > max_his_len:
                if branch == "short":
                    history_codes = history_codes[-max_his_len:]
                elif branch == "long" and window_mode == "rolling_expand":
                    history_codes = history_codes[:max_his_len]
        return "".join(history_codes)

    # =====================
    #       load user group map
    # =====================
    def _infer_test_group_id(self):
        if not self.test_file:
            return None
        name = os.path.basename(str(self.test_file))
        m = re.search(r"test_user_group(\d+)\.csv$", name)
        if m is None:
            m = re.search(r"user_group(\d+)", name)
        if m is None:
            return None
        try:
            g = int(m.group(1))
        except Exception:
            return None
        if g <= 0:
            return None
        return g - 1

    def _load_user_group_map(self):
        candidates = []

        def _add_dir(d):
            if d:
                candidates.append(os.path.join(d, "user_group_map.json"))

        try:
            if self.mode in ("train", "valid") and self.train_file:
                _add_dir(os.path.dirname(str(self.train_file)))

            if self.test_file:
                test_dir = os.path.dirname(str(self.test_file))
                _add_dir(test_dir)
                _add_dir(os.path.dirname(test_dir))

            if self.train_file:
                _add_dir(os.path.dirname(str(self.train_file)))

            for map_path in candidates:
                if os.path.exists(map_path):
                    print(f"Loading user group map from {map_path}")
                    with open(map_path, "r") as f:
                        return json.load(f)
        except Exception as e:
            print(f"Warning: Failed to load user group map: {e}")

        return {}

    # =====================
    #       load csv interacitions
    # =====================
    def _load_from_csv(self):
        def load_split_file(default_dir, given_path, split_name):
            if given_path is not None:
                print(f"✅ Using specified {split_name} file: {given_path}")
                return pd.read_csv(given_path)
            else:
                if not os.path.exists(default_dir):
                    print(f"⚠️ Warning: {split_name} default directory {default_dir} not found. Skipping.")
                    return pd.DataFrame()
                for filename in os.listdir(default_dir):
                    if self.dataset in filename and filename.endswith(".csv"):
                        path = os.path.join(default_dir, filename)
                        print(f"✅ Found {split_name} file: {path}")
                        return pd.read_csv(path)
                return pd.DataFrame()

        # read train / valid / test
        self.train_data = load_split_file(os.path.join(self.data_path, "train"), self.train_file, "train")
        self.valid_data = load_split_file(os.path.join(self.data_path, "valid"), self.valid_file, "valid")
        self.test_data  = load_split_file(os.path.join(self.data_path, "test"),  self.test_file,  "test")

        # read semantic ID file
        info_path = os.path.join(self.data_path, "info", f"{self.dataset}{self.index_file}")
        if not os.path.exists(info_path):
            # 兼容性处理：尝试不带数据集名称前缀的路径
            info_path = os.path.join(self.data_path, "info", self.index_file.lstrip('.'))
            if not os.path.exists(info_path):
                # 再次尝试：直接拼接
                info_path = os.path.join(self.data_path, "info", f"{self.dataset}{self.index_file}")
        
        with open(info_path, 'r') as f:
            self.indices = json.load(f)
        self.identifier_len = len(list(self.indices.values())[0])

    # =====================
    #       item remap
    # =====================
    def _remap_items(self):
        rating_threshold = getattr(self.args, "rating_threshold", 3.0)
        
        def remap_split(df):
            remap_dict = {}
            if df.empty:
                return remap_dict
                
            for index, row in df.iterrows():
                user_col = getattr(self.args, "user_col", "user_id")
                uid = row[user_col] if user_col in row else index
                history_ids = eval(row["history_item_id"])
                target_code = "".join(self.indices[str(row["item_id"])])

                is_negative = False
                if "rating" in row and row["rating"] < rating_threshold:
                    is_negative = True

                history_info = []
                history_code = []
                if "history_rating" in row:
                    history_ratings = eval(row["history_rating"])
                    for i_id, r in zip(history_ids, history_ratings):
                        code = "".join(self.indices[str(i_id)])
                        history_info.append({
                            "code": code,
                            "is_negative": r < rating_threshold
                        })
                        history_code.append(code)
                else:
                    for i_id in history_ids:
                        code = "".join(self.indices[str(i_id)])
                        history_info.append({
                            "code": code,
                            "is_negative": False
                        })
                        history_code.append(code)

                remap_dict[index] = {
                    "user_id": int(uid) if str(uid).isdigit() else abs(hash(str(uid))) % (10**9),
                    "history_info": history_info,
                    "history_code": history_code,
                    "target": target_code,
                    "is_negative": is_negative
                }
            return remap_dict

        self.remapped_train = remap_split(self.train_data)
        self.remapped_valid = remap_split(self.valid_data)
        self.remapped_test  = remap_split(self.test_data)

    # =====================
    #       warm/cold sets
    # =====================
    def get_warm_items(self):
        warm_path = os.path.join(self.data_path, "info", f"{self.dataset}_warm_item.npy")
        if not os.path.exists(warm_path):
            return set()
        warm_items = np.load(warm_path, allow_pickle=True).tolist()
        return {"".join(self.indices[str(i)]) for i in warm_items}

    def get_cold_items(self):
        cold_path = os.path.join(self.data_path, "info", f"{self.dataset}_cold_item.npy")
        if not os.path.exists(cold_path):
            return set()
        cold_items = np.load(cold_path, allow_pickle=True).tolist()
        return {"".join(self.indices[str(i)]) for i in cold_items}

    # =====================
    #       data pre-processing
    # =====================
    def _construct_icl_prompt(self, history_info, target_info):
        prompt = "You are a smart recommendation system for Toys and Games. Below are a few examples of user purchase history and the next item they bought (or disliked):\n\n"
        
        # Sliding window for ICL examples
        full_seq = history_info + [target_info]
        examples_data = []
        
        current_target_idx = len(full_seq) - 1
        
        for target_idx in range(current_target_idx - 1, 0, -1):
            if len(examples_data) >= self.num_icl_examples:
                break
            
            ex_target_info = full_seq[target_idx]
            start_idx = max(0, target_idx - self.max_his_len)
            ex_history_info = full_seq[start_idx : target_idx]
            
            if len(ex_history_info) > 0:
                examples_data.append((ex_history_info, ex_target_info))
            
        examples_data.reverse()
            
        for idx, (ex_history_info, ex_target_info) in enumerate(examples_data):
            prompt += f"Example {idx + 1}:\n"
            prompt += f"History: {''.join([h['code'] for h in ex_history_info])}\n"
            label = "Next Item (Disliked)" if ex_target_info["is_negative"] else "Next Item"
            prompt += f"{label}: {ex_target_info['code']}\n\n"
            
        prompt += "Current User History: " + "".join([h['code'] for h in history_info[-self.max_his_len:]]) + "\n"
        prompt += "Next Item: "
        return prompt

    def _process_train_data(self):
        inter_data = []
        for uid, info in self.remapped_train.items():
            history_info = info["history_info"]
            target = info["target"]
            is_negative = info["is_negative"]
            user_id = info["user_id"]
            history_code = info["history_code"]

            if self.use_icl and self.num_icl_examples > 0:
                target_info = {"code": target, "is_negative": is_negative}
                inters = self._construct_icl_prompt(history_info, target_info)
            else:
                inters = self.prompt.format(history=self._format_history_for_model(history_info))

            group_id = self.user_group_map.get(str(user_id), 4)
            one_data = dict(item=target, inters=inters, user_id=user_id, group_id=group_id)
            if self.routing_enabled and self.train_max_his_len > 0:
                history_code = history_code[-self.train_max_his_len:]
            if self.routing_enabled and len(history_code) > self.routing_recent_len:
                one_data["early_history_text"] = "".join(history_code[:-self.routing_recent_len])
                one_data["recent_history_text"] = "".join(history_code[-self.routing_recent_len:])
            inter_data.append(one_data)
        return inter_data

    def _process_valid_data(self):
        inter_data = []
        for uid, info in self.remapped_valid.items():
            history_info = info["history_info"]
            target = info["target"]
            is_negative = info["is_negative"]
            user_id = info["user_id"]
            history_code = info["history_code"]

            if self.use_icl and self.num_icl_examples > 0:
                target_info = {"code": target, "is_negative": is_negative}
                inters = self._construct_icl_prompt(history_info, target_info)
            else:
                inters = self.prompt.format(history=self._format_history_for_model(history_info))

            group_id = self.user_group_map.get(str(user_id), 4)
            one_data = dict(item=target, inters=inters, user_id=user_id, group_id=group_id)
            if self.routing_enabled and self.train_max_his_len > 0:
                history_code = history_code[-self.train_max_his_len:]
            if self.routing_enabled and len(history_code) > self.routing_recent_len:
                one_data["early_history_text"] = "".join(history_code[:-self.routing_recent_len])
                one_data["recent_history_text"] = "".join(history_code[-self.routing_recent_len:])
            inter_data.append(one_data)
        return inter_data

    def _process_test_data(self):
        inter_data = []
        for row_index, info in self.remapped_test.items():
            history_info = info["history_info"]
            target = info["target"]
            is_negative = info["is_negative"]
            user_id = info["user_id"]
            history_code = info["history_code"]

            if self.use_icl and self.num_icl_examples > 0:
                target_info = {"code": target, "is_negative": is_negative}
                inters = self._construct_icl_prompt(history_info, target_info)
            else:
                inters = self.prompt.format(history=self._format_history_for_model(history_info))

            if self.test_group_id is not None:
                group_id = int(self.test_group_id)
            else:
                group_id = self.user_group_map.get(str(user_id), 4)
            if self.test_max_his_len > 0:
                history_code = history_code[-self.test_max_his_len:]

            # Titles for delta-set semantic analysis
            row = self.test_data.iloc[row_index]
            target_title = str(row["item_title"]) if "item_title" in row.index else ""
            try:
                history_titles = [str(t) for t in eval(row["history_item_title"])] if "history_item_title" in row.index else []
            except Exception:
                history_titles = []
            if self.test_max_his_len > 0:
                history_titles = history_titles[-self.test_max_his_len:]

            one_data = dict(
                item=[target], inters=inters,
                user_id=user_id, group_id=group_id,
                target_title=target_title, history_titles=history_titles,
            )
            if self.routing_enabled and len(history_code) > self.routing_recent_len:
                one_data["early_history_text"] = "".join(history_code[:-self.routing_recent_len])
                one_data["recent_history_text"] = "".join(history_code[-self.routing_recent_len:])
            inter_data.append(one_data)
        print(f"interaction in test: {len(inter_data)}")
        if self.sample_num > 0:
            inter_data = inter_data[:self.sample_num]
        return inter_data

    def _process_test_warm_data(self):
        inter_data = []
        warm_cnt = 0
        for uid, info in self.remapped_test.items():
            history_info = info["history_info"]
            target = info["target"]
            is_negative = info["is_negative"]
            user_id = info["user_id"]
            target_info = {"code": target, "is_negative": is_negative}
            one_data = dict()
            if target in self.warm_items:
                one_data["item"] = [target]
                warm_cnt += 1
            else:
                one_data["item"] = []

            if self.test_group_id is not None:
                group_id = int(self.test_group_id)
            else:
                group_id = self.user_group_map.get(str(user_id), 4)

            if self.use_icl and self.num_icl_examples > 0:
                one_data["inters"] = self._construct_icl_prompt(history_info, target_info)
            else:
                one_data["inters"] = self.prompt.format(history=self._format_history_for_model(history_info))

            one_data["user_id"] = user_id
            one_data["group_id"] = group_id
            inter_data.append(one_data)
        print("warm interaction in test:", warm_cnt)
        return inter_data

    def _process_test_cold_data(self):
        inter_data = []
        cold_cnt = 0
        for uid, info in self.remapped_test.items():
            history_info = info["history_info"]
            target = info["target"]
            is_negative = info["is_negative"]
            user_id = info["user_id"]
            target_info = {"code": target, "is_negative": is_negative}
            one_data = dict()
            if target in self.cold_items:
                one_data["item"] = [target]
                cold_cnt += 1
            else:
                one_data["item"] = []

            if self.test_group_id is not None:
                group_id = int(self.test_group_id)
            else:
                group_id = self.user_group_map.get(str(user_id), 4)

            if self.use_icl and self.num_icl_examples > 0:
                one_data["inters"] = self._construct_icl_prompt(history_info, target_info)
            else:
                one_data["inters"] = self.prompt.format(history=self._format_history_for_model(history_info))

            one_data["user_id"] = user_id
            one_data["group_id"] = group_id
            inter_data.append(one_data)
        print("cold interaction in test:", cold_cnt)
        return inter_data

    def __len__(self):
        return len(self.inter_data)

    def __getitem__(self, index):
        d = self.inter_data[index]
        out = dict(input_ids=d["inters"], labels=d["item"],
                   user_id=d.get("user_id", -1), group_id=d.get("group_id", 4))
        if "early_history_text" in d:
            out["early_history_text"] = d["early_history_text"]
            out["recent_history_text"] = d["recent_history_text"]
        return out


class SeqRecDatasetBlock(BaseDataset):
    """Block-based continual dataset reading PESO-format .all.block_N.json files."""

    def __init__(self, cfg, mode="train", sample_num=-1,
                 current_block=0, num_blocks=5):
        super().__init__(cfg)

        dataset_cfg = _cfg_get(cfg, "dataset", {})
        self.data_path = str(_cfg_get(dataset_cfg, "data_path", ""))
        self.dataset = str(_cfg_get(dataset_cfg, "name", "default"))
        self.index_file = str(_cfg_get(dataset_cfg, "index_file", "_index.json"))

        self.mode = mode
        self.prompt = "{history}"
        self.sample_num = sample_num
        self.current_block = current_block
        self.num_blocks = num_blocks

        self._load_block_data()
        self._remap_block_items()

        if self.mode == 'train':
            self.inter_data = self._process_train_data()
        elif self.mode == 'valid':
            self.inter_data = self._process_valid_data()
        elif self.mode == 'test':
            self.inter_data = self._process_test_data()
        else:
            raise NotImplementedError(f"Unsupported mode: {self.mode}")

    def _load_block_data(self):
        self.block_data = {}
        for block_id in range(self.num_blocks):
            # Look in data_path/D{block_id}/ first (memory_dev D0-D4 structure),
            # then fall back to data_path/dataset/ (peso-style flat structure)
            candidates = [
                os.path.join(self.data_path, f"D{block_id}",
                             f"{self.dataset}.all.block_{block_id}.json"),
                os.path.join(self.data_path, self.dataset,
                             f"{self.dataset}.all.block_{block_id}.json"),
            ]
            found = False
            for block_file in candidates:
                if os.path.exists(block_file):
                    with open(block_file, 'r') as f:
                        self.block_data[block_id] = json.load(f)
                    found = True
                    break
            if not found:
                print(f"Warning: Block file not found at {candidates}")
                self.block_data[block_id] = {}

        info_path = os.path.join(
            self.data_path, "info", f"{self.dataset}{self.index_file}")
        if not os.path.exists(info_path):
            info_path = os.path.join(
                self.data_path, "info", self.index_file.lstrip('.'))
        with open(info_path, 'r') as f:
            self.indices = json.load(f)

    def _remap_item(self, item_id):
        return "".join(self.indices[str(item_id)])

    def _remap_block_items(self):
        self.remapped_blocks = {}
        for block_id in range(self.num_blocks):
            self.remapped_blocks[block_id] = {}
            for uid, data in self.block_data[block_id].items():
                prev = [self._remap_item(i) for i in data.get("previous_block", [])]
                curr = [self._remap_item(i) for i in data.get("current_block", [])]
                self.remapped_blocks[block_id][uid] = {
                    "previous_block": prev,
                    "current_block": curr,
                }

    def _format_history(self, history_codes):
        if self.max_his_len > 0:
            history_codes = history_codes[-self.max_his_len:]
        return "".join(history_codes)

    def _count_users_in_block(self):
        return max(1, len(self.remapped_blocks[self.current_block]))

    def _process_train_data(self):
        inter_data = []
        sparse = 0
        for _, data in self.remapped_blocks[self.current_block].items():
            if len(data["current_block"]) < 3:
                sparse += 1
                continue
            prev = data["previous_block"]
            curr = data["current_block"][:-2]
            full_seq = prev + curr
            for idx in range(len(prev), len(full_seq)):
                inter_data.append(dict(
                    item=full_seq[idx],
                    inters=self._format_history(full_seq[:idx]),
                ))
        print(f"Train sparse user ratio: {sparse / self._count_users_in_block()}")
        return inter_data

    def _process_valid_data(self):
        inter_data = []
        sparse = 0
        for _, data in self.remapped_blocks[self.current_block].items():
            if len(data["current_block"]) < 3:
                sparse += 1
                continue
            prev = data["previous_block"]
            curr = data["current_block"]
            full_seq = prev + curr
            inter_data.append(dict(
                item=full_seq[-2],
                inters=self._format_history(full_seq[:-2]),
            ))
        print(f"Valid sparse user ratio: {sparse / self._count_users_in_block()}")
        return inter_data

    def _process_test_data(self):
        inter_data = []
        sparse = 0
        for _, data in self.remapped_blocks[self.current_block].items():
            if len(data["current_block"]) < 3:
                sparse += 1
                continue
            prev = data["previous_block"]
            curr = data["current_block"]
            full_seq = prev + curr
            inter_data.append(dict(
                item=[full_seq[-1]],
                inters=self._format_history(full_seq[:-1]),
            ))
        print(f"Test sparse user ratio: {sparse / self._count_users_in_block()}")
        return inter_data

    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        return self.new_tokens

    def __len__(self):
        return len(self.inter_data)

    def __getitem__(self, index):
        d = self.inter_data[index]
        return dict(input_ids=d["inters"], labels=d["item"])


def load_datasets_block(cfg, current_block=0):
    train_data = SeqRecDatasetBlock(cfg, mode="train",
                                     current_block=current_block,
                                     num_blocks=cfg.continual.get("num_blocks", 5))
    valid_data = SeqRecDatasetBlock(cfg, mode="valid",
                                     current_block=current_block,
                                     num_blocks=cfg.continual.get("num_blocks", 5))
    return train_data, valid_data


# class SeqRecDatasetCSV(BaseDataset):
#     def __init__(self, args, mode="train", sample_num=-1):
#         super().__init__(args)

#         self.data_path = args.data_path

#         self.mode = mode
#         self.prompt = "What {dataset} products would user be likely to purchase next after buying {dataset} items {history} ?"
#         self.prompt = "{history}"
        
#         self.special_token_for_answer = None
#         self.sample_num = sample_num

#         # load data
#         self._load_from_csv()
#         self._remap_items()
        
#         # load data
#         if self.mode == 'train':
#             self.inter_data = self._process_train_data()
#         elif self.mode == 'valid':
#             self.inter_data = self._process_valid_data()
#         elif self.mode == 'test':
#             self.inter_data = self._process_test_data()
#         elif self.mode == "test_warm":
#             self.warm_items = self.get_warm_items()
#             self.inter_data = self._process_test_warm_data()
#         elif self.mode == "test_cold":
#             self.cold_items = self.get_cold_items()
#             self.inter_data = self._process_test_cold_data()
#         else:
#             raise NotImplementedError


#     def _load_from_csv(self):
#         for filename in os.listdir(os.path.join(self.data_path, "train")):
#             if self.dataset in filename and ".csv" in filename:
#                 self.train_data = pd.read_csv(os.path.join(self.data_path, "train", filename))

#         for filename in os.listdir(os.path.join(self.data_path, "valid")):
#             if self.dataset in filename and ".csv" in filename:
#                 self.valid_data = pd.read_csv(os.path.join(self.data_path, "valid", filename))

#         for filename in os.listdir(os.path.join(self.data_path, "test")):
#             if self.dataset in filename and ".csv" in filename:
#                 self.test_data = pd.read_csv(os.path.join(self.data_path, "test", filename))

#         with open(os.path.join(self.data_path, "info", f"{self.dataset}{self.index_file}"), 'r') as f:
#             self.indices = json.load(f)

#         self.identifier_len = len(list(self.indices.values())[0])

#     def _remap_items(self):
#         self.remapped_train = dict()
#         for index, row in self.train_data.iterrows():
#             uid = index
#             history_ids = eval(row["history_item_id"])
#             target_code = "".join(self.indices[str(row["item_id"])])
#             history_code = ["".join(self.indices[str(i)]) for i in history_ids]
#             self.remapped_train[uid] = [history_code, target_code]
        
#         self.remapped_valid = dict()
#         for index, row in self.valid_data.iterrows():
#             uid = index
#             history_ids = eval(row["history_item_id"])
#             target_code = "".join(self.indices[str(row["item_id"])])
#             history_code = ["".join(self.indices[str(i)]) for i in history_ids]
#             self.remapped_valid[uid] = [history_code, target_code]

#         self.remapped_test = dict()
#         for index, row in self.test_data.iterrows():
#             uid = index
#             history_ids = eval(row["history_item_id"])
#             target_code = "".join(self.indices[str(row["item_id"])])
#             history_code = ["".join(self.indices[str(i)]) for i in history_ids]
#             self.remapped_test[uid] = [history_code, target_code]

#     def get_warm_items(self):
#         self.warm_items = set()
#         warm_items = np.load(os.path.join(self.data_path, "info", f"{self.dataset}_warm_item.npy"), allow_pickle=True).tolist()
#         for i_id in warm_items:
#             self.warm_items.add("".join(self.indices[str(i_id)]))
#         return self.warm_items

#     def get_cold_items(self):
#         self.cold_items = set()
#         cold_items = np.load(os.path.join(self.data_path, "info", f"{self.dataset}_cold_item.npy"), allow_pickle=True).tolist()
#         for i_id in cold_items:
#             self.cold_items.add("".join(self.indices[str(i_id)]))
#         return self.cold_items
    
#     def _process_train_data(self):
#         inter_data = []
#         for uid in self.remapped_train:
#             history, target = self.remapped_train[uid]# input of each training sample
#             one_data = dict()
#             one_data["item"] = target
#             one_data["inters"] = self.prompt.format(history="".join(history)) 
#             inter_data.append(one_data)
#             # ipdb.set_trace()
#         return inter_data
    
#     def _process_valid_data(self):
#         inter_data = []
#         for uid in self.remapped_valid:
#             history, target = self.remapped_valid[uid]
#             one_data = dict()
#             one_data["item"] = target
#             one_data["inters"] = self.prompt.format(history="".join(history)) 
#             inter_data.append(one_data)
#         return inter_data

#     def _process_test_data(self):
#         inter_data = []
#         for uid in self.remapped_test:
#             history, target = self.remapped_test[uid]
#             one_data = dict()
#             one_data["item"] = [target]
#             one_data["inters"] = self.prompt.format(history="".join(history)) 
#             inter_data.append(one_data)

#         print("interaction in test:", len(inter_data))
#         if self.sample_num > 0:
#             inter_data = inter_data[:self.sample_num]

#         return inter_data
    
#     def _process_test_warm_data(self):
#         warm_cnt = 0
#         inter_data = []
#         for uid in self.remapped_test:
#             history, target = self.remapped_test[uid]
#             one_data = dict()
#             gold = []
#             if target in self.warm_items:
#                 gold.append(target)
#                 warm_cnt += 1
#             one_data["item"] = gold
#             one_data["inters"] = self.prompt.format(history="".join(history))
#             inter_data.append(one_data)
#         print("warm interaction in test:", warm_cnt)

#         if self.sample_num > 0:
#             inter_data = inter_data[:self.sample_num]

#         return inter_data
    
#     def _process_test_cold_data(self):
#         inter_data = []
#         cold_cnt = 0
#         for uid in self.remapped_test:
#             history, target = self.remapped_test[uid]
#             one_data = dict()
#             gold = []
#             if target in self.cold_items:
#                 gold.append(target)
#                 cold_cnt += 1
#             one_data["item"] = gold
#             one_data["inters"] = self.prompt.format(history="".join(history)) 
#             inter_data.append(one_data)
#         print("cold interaction in test:", cold_cnt)

#         if self.sample_num > 0:
#             inter_data = inter_data[:self.sample_num]

#         return inter_data

#     def __len__(self):
#         return len(self.inter_data)

#     def __getitem__(self, index):
#         d = self.inter_data[index]
#         return dict(input_ids=d["inters"], labels=d["item"])