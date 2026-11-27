import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from utils.register import registry

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import json 

import argparse
import method 
import visual_engine

CAT_SHORT2LONG = {
    'pdtt': 'PubMed_test_tiny',
    'pdt': 'PubMed_test',
    'pdd': 'PubMed_val',
    'clstt': 'PathCLS_test_tiny',
    'clst': 'PathCLS_test',
    'clsd': 'PathCLS_val',
    # 'sptt': 'SocialPath_test_tiny',
    # 'spt': 'SocialPath_test',
    # 'spd': 'SocialPath_val',
    'at': 'Atlas_test',
    'att': 'Atlas_test_tiny',
    'ad': 'Atlas_val',
    'edutt': 'EduContent_test_tiny',
    'edut': 'EduContent_test',
    'edud': 'EduContent_val'
}


class VQA_Dataset(Dataset):
    def __init__(self, args):
        self.dataset_name = args.dataset_name
        if self.dataset_name == "PATHMMU":
            self.path = args.pathmmu_path
            self.category = CAT_SHORT2LONG[args.category]
            self.data = self._load_dataset(self.dataset_name)
        else:
            raise Exception("Dataset not supported")

    def _load_dataset(self, dataset_name=None):
        if dataset_name in "PATHMMU":
            file_path = os.path.join(self.path, "data.json")
            with open(file_path) as fp:
                data = json.load(fp)
            
            split = '_'.join(self.category.split('_')[1:])
            category = self.category.split('_')[0]
            samples = data[category][split]
            return samples
        else:
            raise Exception("Dataset not supported")

    def _parse_image_path(self, row_dict):
        if self.dataset_name == "PATHMMU":
            return os.path.join(self.path, "images", row_dict['img'])
        else:
            raise Exception("Dataset not supported")

    def __getitem__(self, idx):
        if 0 <= idx < len(self.data):
            # row = self.data.iloc[idx]
            # row_dict = row.to_dict()
            row_dict = self.data[idx]
            img_path = self._parse_image_path(row_dict)
            img = Image.open(img_path)
            question = row_dict['question']
            answer = row_dict['answer']
            if 'q_type' in row_dict:
                q_type = row_dict["q_type"]
            else: 
                q_type = None

            if 'options' in row_dict:
                options = '\n'.join(row_dict['options'])
            else: 
                options = None 

            data = (img, question, options, answer, img_path, q_type)
            return data
        else:
            raise Exception("Dataset index out of range")

    def __len__(self):
        return len(self.data)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--v_engine', default='LLava', choices=['LLava'])
    parser.add_argument('--checker', default='LLava', choices=['LLava'])
    parser.add_argument('--method', type=str, default='PathCoT', help='PathCoT, EECoTv1, EECoTv2')
    parser.add_argument('--dataset_name', default='PATHMMU', choices=['PATHMMU'])
    parser.add_argument('--pathmmu_path', default='/home/zjj/zjj/data/vqa/pathmmu', help='Path to the pathmmu file folder')
    parser.add_argument('--category', default='edutt', help=f'choose from {CAT_SHORT2LONG.keys()}')
    parser.add_argument('--max_retries', type=int, default=3)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = get_parser()
    dataset = VQA_Dataset(args)

    if args.dataset_name == "PATHMMU":
        args.dataset_name = "PATHMMU" + "_" + args.category

    method = registry.get_class(args.method)(dataset, args)
    method.run()
