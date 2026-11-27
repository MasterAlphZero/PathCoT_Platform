import os

import numpy as np

from method.PathCoT import *
from utils.output_utils import dict2sent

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


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--v_engine', default='LLava', choices=['LLava'])
    parser.add_argument('--checker', default='LLava', choices=['LLava'])
    parser.add_argument('--method', type=str, default='PathCoT', help='PathCoT, EECoTv1, EECoTv2')
    parser.add_argument('--category', default='edutt', help=f'choose from {CAT_SHORT2LONG.keys()}')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--question', type=str)
    parser.add_argument('--q_type',
                        choices=['diagnosis', 'prognosis', 'morphology', 'treatment'],
                        help='问题类型：diagnosis(诊断), prognosis(预后), morphology(形态学), treatment(治疗)')

    args = parser.parse_args()

    return args


def infer_question_type(question: str) -> str:
    """基于关键词的问题类型推断"""
    type_keywords = {
        'diagnosis': ['诊断', '类型', '良性恶性', 'ER', 'PR', 'HER2'],
        'prognosis': ['预后', '生存率', '复发风险', '分期'],
        'morphology': ['形态', '核分裂', '排列方式', '异型性'],
        'treatment': ['治疗', '化疗', '靶向', '手术方案']
    }

    for q_type, keywords in type_keywords.items():
        if any(kw in question for kw in keywords):
            return q_type
    return 'general'


def run_single_sample(image, question, qtype=None, img_path=None):
    args = get_parser()
    """
    处理单个样本的推理函数，适用于Gradio的gr.Interface
    :param image: 上传的图像
    :param question: 用户输入的文本描述
    :return: 模型的回答
    """
    # 将图像转换为numpy数组
    if image is None:
        return "请先上传图像再进行分析。"

    # img = np.array(image)

    # 创建question_dict
    question_dict = {
        'id': 0,  # 单个样本，ID固定为0
        'question': question,
        'answer': None,  # 单个样本不需要答案
        'q_type': qtype,  # 单个样本不需要问题类型
        'options': None  # 单个样本不需要选项
    }

    v_engine = registry.get_class(args.v_engine)(device=args.device)
    checker = None
    if args.checker == args.v_engine:
        checker = v_engine
    else:
        checker = registry.get_class(args.checker)(device=args.device)
    # 处理caption模块
    input_prompt, caption_prompt = prepare_caption_prompt(question, None)
    caption = v_engine.get_response(input_prompt, image, img_path, caption_prompt)
    question_dict['caption'] = caption

    # 处理decision模块
    input_prompt, decision_prompt = prepare_decision_prompt(question, None, caption)
    decision = v_engine.get_response(input_prompt, image, img_path, decision_prompt)
    question_dict['decision'] = decision

    # 处理expert模块
    expert_contents = split_task(decision)
    expert_responses = {}
    for expert_name, expert_content in expert_contents.items():
        expert_prompt = f'You are a/an {expert_name} expert. Your task: {expert_content}. You should provide the specialized knowledge and insights based on the given image\nAs a specialist, you must identify and confirm only the specific, observable features present in the image, without any speculation.\nAvoid generalizations or assumptions.'
        cur_prompt = f'You should provide the specialized knowledge and insights based on the given image. Every description must be derived solely from what is visibly present in the image, without relying on external knowledge or common sense. Ensure precision and objectivity in your observations.'
        expert_responses[expert_name] = v_engine.get_response(cur_prompt, image, img_path, expert_prompt)

    expert_summary = dict2sent(expert_responses)
    question_dict['experts'] = expert_summary

    # 获取最终答案
    _, summary_prompt = summary(question_dict)
    final_answer = v_engine.get_response(summary_prompt, image, img_path)
    question_dict['first_pred'] = final_answer.strip()

    # 如果需要检查器，则调用检查器
    if checker is not None:
        direct_prompt = get_direct_promt(question_dict)
        direct_answer = v_engine.get_response(direct_prompt, image, img_path)
        question_dict['direct_pred'] = direct_answer
        # if final_answer == direct_answer:
        #     question_dict['final_pred'] = final_answer
        #     question_dict['checker_rationale'] = postprocess_prompt(final_answer)[1]
        #     return question_dict

        _, checker_prompt = get_checker_prompt(question_dict)
        checker_answer = checker.get_response(checker_prompt, image, img_path)
        # print("checker_answer: "+checker_answer)
        final_answer, checker_rationale = postprocess_prompt(checker_answer)
        question_dict['final_pred'] = final_answer
        question_dict['checker_rationale'] = checker_rationale
    print(question_dict)
    return question_dict


if __name__ == '__main__':
    args = get_parser()
    args.question = "分析图像中的细胞排列，可以识别哪种模式？\
                A) 细胞排列成分化良好的管状结构。\
                B) 细胞无明显的排列模式，分散在一起。\
                C) 细胞均匀分布，伴有广泛的纤维化。\
                D) 细胞形成巢状，显示出合胞体模式区域。"
    # args.question = "请分割出这张病理图像中细胞密度较高、暗示潜在肿瘤形成的区域"
    # 自动推断问题类型（若未指定）
    if not args.q_type:
        args.q_type = infer_question_type(args.question)
        print(f"自动推断问题类型为：{args.q_type}")
    img_path = "seg_result.jpg"
    img = Image.open(img_path)
    img.resize((336, 336))
    answer = run_single_sample(img, args.question, args.q_type, img_path)
