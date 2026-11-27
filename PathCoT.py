import os 
import re

import numpy as np

from utils.output_utils import dict2sent, format_json_out_put, filter_finished, ensure_dir, format_output_filepath
from tqdm import tqdm
from utils.register import register_class, registry
from .base_method import BaseMethod
import json 

from .PathCoT_prompt import DESCRIPTION_PROMPT
def prepare_caption_prompt(question, options): 
    # if options is not None: 
    #     input_prompt = 'Question:\n{}\nOptions:\n{}'.format(question, options) 
    # else: 
    #     input_prompt = 'Question:\n{}'.format(question)
    input_prompt = 'Question:\n{}'.format(question) + '\n Following the system instruction and provide your response in the required format.'
    caption_prompt = DESCRIPTION_PROMPT 
 
    return input_prompt, caption_prompt

def postprocess_rationale_prompt(description):
    caption_pattern = r"Caption:([\s\S]+?)Rationale"
    rationale_pattern = r"Rationale:([\s\S]+?)Answer:"
    answer_pattern = r"Answer:([\s]*(.*))"

    # Extract each section
    caption = re.search(caption_pattern, description)
    rationale = re.search(rationale_pattern, description)
    answer = re.search(answer_pattern, description)

    return caption.group(1), rationale.group(1), answer.group(1)

from .PathCoT_prompt import DECISION_PROMPT
def prepare_decision_prompt(question, options, caption):
    if options is not None:
        input_prompt = 'Question:\n{}\nOptions:\n{}'.format(question, options)
    else:
        input_prompt = 'Question:\n{}'.format(question)
    # input_prompt = input_prompt + '\n' + 'Description:\n {}'.format(caption)
    input_prompt += '\n Following the system instruction and provide your response in the required format.'
    decision_prompt = DECISION_PROMPT
    return input_prompt, decision_prompt


def split_task(decision):
    keywords = ["N/A", "Not required", "Not needed", "None", "No", "List the objects to be identified or counted in the image", "Specify the text or information to be extracted from the image", "Pose any specific questions you have about the image that require deeper visual analysis"]

    prompt = decision
    if not prompt.endswith('\n'):
        prompt += '\n'  

    filter_mathches = {}
    matches = re.findall(r'Morphology Expert\*{0,2}:\*{0,2}\s*(.*?)\n', prompt) 
    if matches:
        for i in range(len(matches)):
            if not any(keyword in matches[i] for keyword in keywords):
                if 'Morphology Expert' not in filter_mathches:
                    filter_mathches['Morphology Expert'] = ''
                filter_mathches['Morphology Expert'] += matches[i] + '\n'
                # filter_mathches.append(f"Morphology Expert: " + matches[i])
                
    matches = re.findall(r'Cellular Expert\*{0,2}:\*{0,2}\s*(.*?)\n', prompt) 
    if matches:
        for i in range(len(matches)):
            if not any(keyword in matches[i] for keyword in keywords):
                if 'Cellular Expert' not in filter_mathches:
                    filter_mathches['Cellular Expert'] = ''
                filter_mathches['Cellular Expert'] += matches[i] + '\n'
                # filter_mathches.append(f"Cellular Expert: " + matches[i])

    matches = re.findall(r'Tissue Expert\*{0,2}:\*{0,2}\s*(.*?)\n', prompt) 
    if matches:
        for i in range(len(matches)):
            if not any(keyword in matches[i] for keyword in keywords):
                if 'Tissue Expert' not in filter_mathches:
                    filter_mathches['Tissue Expert'] = ''
                filter_mathches['Tissue Expert'] += matches[i] + '\n'
                # filter_mathches.append(f"Tissue Expert: " + matches[i])

    matches = re.findall(r'Biomarker Expert\*{0,2}:\*{0,2}\s*(.*?)\n', prompt) 
    if matches:
        for i in range(len(matches)):
            if not any(keyword in matches[i] for keyword in keywords):
                if 'Biomarker Expert' not in filter_mathches:
                    filter_mathches['Biomarker Expert'] = ''
                filter_mathches['Biomarker Expert'] += matches[i] + '\n'
                # filter_mathches.append(f"Biomarker Expert: " + matches[i])

    return filter_mathches

from .PathCoT_prompt import EXECUTION_PROMPT
def summary(question_dict): 

    execution_prompt = EXECUTION_PROMPT

    execution_prompt = (
        "You are a knowledgeable pathologist and skilled in information integration.\n"
        "Please answer the questions based on the given image and the additional information.\n"
        "The additional information may assist you, but do not rely solely on it, as it may not always be effective.\n"
    )
    #  "The additional information may assist you. Do not rely solely on additional information, as the provided additional information may not always be effective.\n"
    if 'options' in question_dict and question_dict['options'] is not None:
        summary_prompt =  f"Please answer the following case:\n Question: {question_dict['question']}\n Options: {question_dict['options']}"
    else: 
        summary_prompt =  f"Please answer the following case:\n Question: {question_dict['question']}"

    summary_prompt += '\n Additional information: '
    summary_prompt += f"\n Caption: {question_dict['caption']}\n Expert Knowledge:{question_dict['experts']}"

    if 'supplement' in question_dict:
        summary_prompt += f"\n Supplement: {question_dict['supplement']}"
    
    if 'options' in question_dict and question_dict['options'] is not None:
        summary_prompt = execution_prompt + summary_prompt + "\n Please directly answer with the option's letter from the given choices"
    elif 'q_type' in question_dict and question_dict['q_type'] == "yes/no":
        summary_prompt = execution_prompt + summary_prompt + '\n Answer with yse/no directly' #' yse/no?' 
    else: 
        summary_prompt = execution_prompt + summary_prompt + "\n Please answer the question."
    return execution_prompt, summary_prompt 
    

def get_direct_promt(question_dict):
    prompt = f"Question: {question_dict['question']} \n" \
             f"Please directly answer the question based on the given image."
    return prompt

from .PathCoT_prompt import CHECKER_PROMPT

def get_checker_prompt(question_dict): 

    #  "The additional information may assist you. Do not rely solely on additional information, as the provided additional information may not always be effective.\n"
    if 'options' in question_dict and question_dict['options'] is not None:
        summary_prompt =  f"Here are the question:\n Question: {question_dict['question']}\n Options: {question_dict['options']}"
    else: 
        summary_prompt =  f"Here are the question:\n Question: {question_dict['question']}"
    
    # summary_prompt =  f"Please answer the question with rationale:\n Question: {question_dict['question']}"
    
    candidate_answers = f"\n Candidates: \n Candidate Answer1: {question_dict['first_pred']}\n Candidate Answer2: {question_dict['direct_pred']}"

    summary_prompt = CHECKER_PROMPT + summary_prompt + candidate_answers
    # summary_prompt = summary_prompt + candidate_answers 
    return CHECKER_PROMPT, summary_prompt 

def postprocess_prompt(description):
    answer_pattern = r"Answer:([\s\S]+?)Rationale"
    rationale_pattern = r"Rationale:([\s]*(.*))"

    # Extract each section
    answer = re.search(answer_pattern, description)
    rationale = re.search(rationale_pattern, description)

    return answer.group(1).strip(), rationale.group(1).strip()

@register_class(alias="PathCoT")
class PathCoT(BaseMethod):
    def __init__(self, dataset, args):
        self.dataset = dataset

        self.max_retries = args.max_retries

        self.v_engine = registry.get_class(args.v_engine)(device=args.device)
        if args.checker == args.v_engine:
            self.checker = self.v_engine
        else: 
            self.checker = registry.get_class(args.checker)(device=args.device)
        
        self.output_file_path = f'./outputs/{args.v_engine}/{args.checker}/{args.method}/{args.method}_{args.dataset_name}.jsonl'

        ensure_dir(self.output_file_path)
        self.middle_output_file_path = self.output_file_path.replace(".jsonl", "_middle.jsonl")
        if not os.path.exists(self.middle_output_file_path):
            with open(self.middle_output_file_path, 'w') as json_file:
                json_file.write("")
        
        self.all_output_file_path = self.output_file_path.replace(".jsonl", "_all.jsonl")
        if not os.path.exists(self.all_output_file_path):
            with open(self.all_output_file_path, 'w') as json_file:
                json_file.write("")

    def run(self):
        for round_count in range(self.max_retries):
            print("Start {} round of answering questions.".format(round_count + 1))
            middle_data = [json.loads(line) for line in open(self.middle_output_file_path)]
            middle_ids = [int(item["id"]) for item in middle_data]
            todo_list = filter_finished(len(self.dataset), self.output_file_path)
            if not todo_list:
                print("All questions have been answered.")
                return
            for idx in tqdm(todo_list):
                question_dict = {}
                question_dict['id'] = idx
                img, question, options, answer, img_path, q_type = self.dataset[idx] 
                question_dict['question'] = question 
                question_dict['answer'] = answer
                question_dict['q_type'] = q_type
                if options is not None:
                    question_dict['options'] = options 
                
                if int(idx) in middle_ids:
                    question_dict = [item for item in middle_data if item["id"] == idx][0] 
                    caption = question_dict['caption']
                    decision = question_dict['decision']
                    # description = [item["Description"] for item in middle_data if item["id"] == idx][0] 
                else: 
                    input_prompt, caption_prompt = prepare_caption_prompt(question, options)
                    caption = self.v_engine.get_response(input_prompt, img, img_path, caption_prompt) 
                    question_dict['caption'] = caption 
                    
                    # Decision module 
                    input_prompt, decision_prompt = prepare_decision_prompt(question, options, caption) 
                    decision = self.v_engine.get_response(input_prompt, img, img_path, decision_prompt)
                    question_dict['decision'] = decision 
                    
                    with open(self.middle_output_file_path, 'a') as json_file:
                        json_file.write(json.dumps(question_dict) + '\n')

                    # format_json_out_put(question, answer, description, idx, self.middle_output_file_path)
                # Expert module
                expert_contents = split_task(decision) 
                expert_responses = {}
                for expert_name, expert_content in expert_contents.items():
                    expert_prompt = f'You are a/an {expert_name} expert. Your task: {expert_content}. You should provide the specialized knowledge and insights based on the given image\nAs a specialist, you must identify and confirm only the specific, observable features present in the image, without any speculation.\nAvoid generalizations or assumptions.'
                    # input_prompt = f'Provide the specialized knowledge and insights required to answer the question based on the given image and the following prompt: {expert_prompt}' 
                    cur_prompt = f'You should provide the specialized knowledge and insights based on the given image. Every description must be derived solely from what is visibly present in the image, without relying on external knowledge or common sense. Ensure precision and objectivity in your observations.' 

                    expert_responses[expert_name] = self.v_engine.get_response(cur_prompt, img, img_path, expert_prompt)
                    # llava_med_responses[expert_name] = self.expert_engine.get_response(cur_prompt, img, img_path, expert_prompt) 

                expert_summary = dict2sent(expert_responses)
                question_dict['experts'] = expert_summary 

                _, summary_prompt = summary(question_dict)

                final_answer = self.v_engine.get_response(summary_prompt, img, img_path)
                question_dict['first_pred'] = final_answer.strip()   
                print(final_answer, question_dict['answer'])

                if self.checker is not None: 
                    direct_prompt = get_direct_promt(question_dict)
                    direct_answer = self.v_engine.get_response(direct_prompt, img, img_path)
                    question_dict['direct_pred'] = direct_answer 

                    _, checker_prompt = get_checker_prompt(question_dict)
                    checker_answer = self.checker.get_response(checker_prompt, img, img_path)
                    final_answer, checker_rationale = postprocess_prompt(checker_answer) 
                    question_dict['final_pred'] = final_answer 
                    question_dict['checker_rationale'] = checker_rationale

                with open(self.all_output_file_path, 'a') as json_file:
                    json_file.write(json.dumps(question_dict) + '\n')
                format_json_out_put(question, answer, final_answer, idx, self.output_file_path)

