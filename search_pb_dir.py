import os
from numpy.core.fromnumeric import _argpartition_dispatcher
import pandas as pd
import numpy as np

def search_pb_dir(path) :

    pb_dict = dict()
    for entry in os.scandir(path) :
        if entry.name.endswith("txt") :
            pb_lemma = entry.name[:-4]
            with open(entry, "r") as file :
                gold_paths = []
                lines = file.readlines()
                for line in lines :

                    i = 0; colon_counter = 0; file_idx = -1; line_num = -1
                    while i < len(line) :
                        if colon_counter > 2 :
                            break
                        if line[i] == ":" :
                            colon_counter += 1
                            if colon_counter == 1 :
                                file_idx = i
                            elif colon_counter == 2 :
                                line_num = int(line[file_idx+1:i])
                        i += 1
                    filepath = line[:file_idx]
                    gold_paths.append((filepath, line_num)) #each value of a key is a tuple: (filepath, line_num)
            pb_dict[pb_lemma] = gold_paths
            #data/ontonotes/nw/p2.5_c2e/00/p2.5_c2e_0072.gold_conll:213:ontonotes/nw/p2.5_c2e/00/p2.5_c2e_0072
    return pb_dict

def extract_annotation_and_sentence(df) :
    ann_df = {}

    #for each lemma document (e.g. break01.txt)
    for lemma, paths in df.items() :
        lemma_check = lemma[:-2] + "." + lemma[-2:]

        lemma_hits = []

        #for each filepath in the lemma document:
        for path_tuple in paths :
            #Unpack path_tuple
            path = path_tuple[0]; line_num = path_tuple[1]
            dir_path = "/Users/Daniel/Desktop/propbank-release-master/"
            full_path = dir_path + path
            with open(full_path, "r") as file:
                line_num_idx = line_num - 1
                lines = file.readlines()
                gold_line = lines[line_num_idx]
                #print(gold_line)
                #splitting by tab doesn't work
                gold_tabs = gold_line.split()
                lemma_check = lemma[:-2] + "." + lemma[-2:]
                if lemma_check != gold_tabs[7] : #get rid of duplicates
                    continue
                
                """
                Indices are the Python off-by-one indices.
                    [0] = filename
                    [1] = Sentence Number
                    [2] = Token Number
                    [3] = word
                    [4] = Penn TreeBank POS
                    [5] = Syntax Tree Structure
                    [6] = verb lemma
                    [7] = PropBank frame
                    [8] = ARG-X first lemma
                    [9] = ARG-X second lemma
                    [10] = ARG-X third lemma,
                    ...and so on
                """

                #Extract Sentence
                sentence = ""

                #Find starting idx
                start_idx = line_num_idx
                done = False
                while not done :
                    start_idx -= 1
                    if lines[start_idx].isspace() :
                        done = True
            
                #Find ending idx
                end_idx = line_num_idx
                done = False
                while not done :
                    end_idx += 1
                    if lines[end_idx].isspace() :
                        done = True

                for idx in range(start_idx + 1, end_idx) :
                    line_tabs = lines[idx].split()
                    sentence += line_tabs[3] + " "
                sentence = sentence[:-1] #remove trailing space bar

                #Extract args
                args = [] # list of tuples

                #Find v_idx, the column number of the ARGs of the PropBank verb
                v_idx = -1
                for i in range(8, len(gold_tabs)) :
                    if gold_tabs[i] == "(V*)" :
                        v_idx = i
                
                for i in range(start_idx + 1, end_idx) :
                    curr_line = lines[i].split()
                    word = curr_line[3]
                    arg_label = curr_line[v_idx]

                    if arg_label[0] == "(" :
                        a = arg_label.strip("(")
                        b = a.strip(")")
                        c = b.strip("*")
                        arg = c
                        arg_tuple = (word, arg)
                        args.append(arg_tuple)

                clean_args = ""
                for arg in args :
                    word, arg_l = arg
                    s = arg_l + ":  " + word
                    clean_args += s + '\n'
                clean_args = clean_args[:-1] #remove trailing '\n'
                output_row = (sentence, clean_args)
                lemma_hits.append(output_row)
        ann_df[lemma_check] = lemma_hits
    return ann_df

# def extract_annotation_and_sentence_conll(conll_file) :
#     ann_df = {}

#     lemmas = ["starve", "fire", "clean_up", "bleed", "hemorrhage", "derive", "materialize", "congeal", "color", "flash",
#     "blush", "percolate", "circulate", "acidify", "sit", "pack", "progress", "rot", "carry", "present", "flare", "age",
#     "mix", "iron_out", "suffer", "deteriorate", "ossify", "dull", "simmer", "warp", "plateau", "graduate", "burn", "populate",
#     "distort", "pile", "wash_up", "squish", "lighten", "cancel", "postpone", "screw", "condense", "cool", "apply", "read", "release", "smother", "cluster", "group", "glaze_over", "smart", "fasten", "slop", "set_up", "cut_off", "quiet", "flatten_out", "vary", "clot", "shear", "figure", "chain", "pale", "shatter", "unify", "broach", "relinquish", "cohere", "clarify", "throw", "tarnish", "mend", "lance",
#     "fatigue", "wipe", "seat", "complete", "interview", "brain", "adapt", "fly", "review", "rile", "agitate", "spend", "benefits",
#     "figure", "fire", "start", "startle", "play", "torch", "screen", "run", "inoculate", "sear", "revive", "interleave", "pour",
#     "render", "animate", "translate", "augur", "calm", "calm_down", "soothe", "erase", "soothe", "erase", "recover", "gut", "save", "house", "ticket", "write", "throw", "disband",
#     "look", "eat", "read", "hang", "identify", "meet", "smell", "feel", "taste", "sound", "swarm", "crawl", "burst", "explode",
#     "swim", "code", "flush", "clank", "rate", "thrill", 
#     "scare", "edit", "heap", "pile", "generalize", "cool", "teach", "tire", "sell", "benefit", "resonate", "box", "double-feature", "dub",
#     "evidence", "arm", "start", "bake", "ride", "fish", "sleep",
#     "revolt", "embarrass", "thrill", "scare", "delight", "grieve", "sadden", "gladden", "swoon", "mourn"
#     ]

#     with open(conll_file, "r") as file :
#         lines = file.readlines()

#         for lemma in lemmas:
#             """
#             Indices are the Python off-by-one indices.
#                 [0] = filename
#                 [1] = Sentence Number
#                 [2] = Token Number
#                 [3] = word
#                 [4] = Penn TreeBank POS
#                 [5] = Syntax Tree Structure
#                 [6] = verb lemma
#                 [7] = PropBank roleset number
#                 [8] = ARG-X first lemma
#                 [9] = ARG-X second lemma
#                 [10] = ARG-X third lemma,
#                 ...and so on
#             """

#             line_num_idx = 0
#             for i, line in enumerate(lines) :
#                 cols = line.split()
#                 if cols[6] == lemma :
#                     line_num_idx = i

#             #Extract Sentence
#             sentence = ""

#             #Find starting idx
#             start_idx = line_num_idx
#             done = False
#             while not done :
#                 start_idx -= 1
#                 if lines[start_idx].isspace() or start_idx == 0 :
#                     done = True
        
#             #Find ending idx
#             end_idx = line_num_idx
#             done = False
#             while not done :
#                 end_idx += 1
#                 if lines[end_idx].isspace() :
#                     done = True

#             if start_idx > 0 :
#                 for idx in range(start_idx, end_idx) :
#                     line_tabs = lines[idx].split()
#                     sentence += line_tabs[3] + " "
#             else :
#                  for idx in range(start_idx + 1, end_idx) :
#                     line_tabs = lines[idx].split()
#                     sentence += line_tabs[3] + " "

#             sentence = sentence[:-1] #remove trailing space bar

#             #Extract args
#             args = [] # list of tuples

#             #Find v_idx, the column number of the ARGs of the PropBank verb
#             v_idx = -1
#             for i in range(8, len(gold_tabs) :
#                 if gold_tabs[i] == "(V*)" :
#                     v_idx = i
            
#             for i in range(start_idx + 1, end_idx) :
#                 curr_line = lines[i].split()
#                 word = curr_line[3]
#                 arg_label = curr_line[v_idx]

#                 if arg_label[0] == "(" :
#                     a = arg_label.strip("(")
#                     b = a.strip(")")
#                     c = b.strip("*")
#                     arg = c
#                     arg_tuple = (word, arg)
#                     args.append(arg_tuple)

#             clean_args = ""
#             for arg in args :
#                 word, arg_l = arg
#                 s = arg_l + ":  " + word
#                 clean_args += s + '\n'
#             clean_args = clean_args[:-1] #remove trailing '\n'
#             output_row = (sentence, clean_args)
#             lemma_hits.append(output_row)
#             ann_df[lemma_check] = lemma_hits
#         return ann_df

def export_to_excel(ann_df) :
    #https://stackoverflow.com/questions/32957441/putting-many-python-pandas-dataframes-to-one-excel-worksheet

    dfs = []
    lemmas = []
    for lemma, lemma_hits in ann_df.items() :


        sents = []
        valences = []
        for output_row in lemma_hits :
            sent, args = output_row
            sents.append(sent)
            valences.append(args)

        lemma_dict = {"Sentence":sents, "Valence":valences}

        output_df = pd.DataFrame.from_dict(lemma_dict)
        dfs.append(output_df)
        lemmas.append(lemma)

    writer = pd.ExcelWriter('conll_2009_results.xlsx', engine="xlsxwriter") 
    for df, sheet in zip(dfs, lemmas) :
        df.to_excel(writer, sheet_name=sheet, startrow=0, startcol=0)

    #Formatting
    workbook = writer.book

    '''
    Sources:
    https://xlsxwriter.readthedocs.io/example_pandas_column_formats.html
    https://stackoverflow.com/questions/71826320/python-add-line-breaks-into-excel-cells-while-exporting-the-dataframe
    '''
    for sheet in lemmas :
        worksheet = writer.sheets[sheet]
        format_wrap = workbook.add_format({
            'text_wrap': True
            }
        )
        worksheet.set_column(1,1,75,format_wrap)
        worksheet.set_column(2,2,50,format_wrap)
    writer.save()

    
if __name__ == "__main__" :
    corpus_path = "/Users/Daniel/Desktop/conll_2009"
    df = search_pb_dir(corpus_path)
    ann_df = extract_annotation_and_sentence_conll(df)
    export_to_excel(ann_df)