import re
import pandas as pd
configfile: 'config.yaml'

laureate_path = config['laureate_path']
dryad_path = config['dryad_path']
dryad_survey_path = config['dryad_survey_path']
window_sizes_sec = list(config['epochs'].keys())
standardizations = ['standardized', 'not_standardized']
percentages_data = config['percentages_data']
overlaps = config['overlaps']
model_types = ['CNN', 'ML']
folds = list(range(3))
seed_ns = range(len(config['seeds']))

# With 100% of the data no dates are removed, so the near/far splits are identical to the base split:
# for percentage_data == 1 reuse the base predictions instead of retraining the models
def reuse_full_data(path):
    def input_fn(w):
        if float(w.percentage_data) == 1:
            return re.sub(r'\{percentage_data\}_(near|far|\{scenario\})', '{percentage_data}', path).format(**dict(w.items()))
        return path.format(**dict(w.items()))
    return input_fn

rule all:
    input: # Results main paper
           # Figure 2
           'results/LAUREATE/180_sec/distribution_attendance.pdf',
           'results/Dryad/distribution_attendance.pdf',
           
           # Table 2 (tot: 12)
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_session.tex',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_window.tex',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_pairs.tex',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_session.tex',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_window.tex',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_pairs.tex',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_session.tex',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_window.tex',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_pairs.tex',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_session.tex',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_window.tex',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_pairs.tex',
           
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_session.csv',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_window.csv',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_per_pairs.csv',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_session.csv',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_window.csv',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_per_pairs.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_session.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_window.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_per_pairs.csv',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_session.csv',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_window.csv',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_per_pairs.csv',

           # Figure 5
           'results/Dryad/standardized/CNN/180_sec/BVP_aggregated_confusion_matrix_all_pairs.pdf',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_aggregated_confusion_matrix_all_pairs.pdf',

           'results/Dryad/standardized/CNN/180_sec/BVP_aggregated_confusion_matrix_all_pairs.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_aggregated_confusion_matrix_all_pairs.csv',
           
           # Table 1 (tot: 10)
           'results/Dryad/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.tex',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.tex',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.tex',
           'results/LAUREATE/1/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.tex',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.tex',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.tex',

           'results/Dryad/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.csv',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/Dryad/standardized/ML/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.csv',
           'results/Dryad/standardized/CNN/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.csv',
           'results/LAUREATE/1/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/LAUREATE/1/standardized/ML/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.csv',
           'results/LAUREATE/1/standardized/CNN/180_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.csv',

           # Results appendix 
           # Table 3
           'results/LAUREATE/1/BVP_evaluation_metrics.tex',

           'results/LAUREATE/1/BVP_evaluation_metrics.csv',
           # Table 4
           'results/LAUREATE/overlap/1/standardized/CNN/180_sec/BVP_evaluation_metrics.tex',

           'results/LAUREATE/overlap/1/standardized/CNN/180_sec/BVP_evaluation_metrics.csv',
           # Table 5
           'results/LAUREATE/near/standardized/CNN/180_sec/BVP_evaluation_metrics.tex',

           'results/LAUREATE/near/standardized/CNN/180_sec/BVP_evaluation_metrics.csv',
           # Table 6
           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics.tex',

           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics.csv',
           # Figure 7
           'results/LAUREATE/standardized/CNN/180_sec/BVP_aggregated_metrics_percentage_MCC.pdf',

           'results/LAUREATE/standardized/CNN/180_sec/BVP_aggregated_metrics_percentage.csv',
           # Tops near / far (SNN and XGBoost) and plot
           'results/LAUREATE/near/standardized/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics_tops.tex',
           'results/LAUREATE/standardized/180_sec/BVP_aggregated_metrics_percentage_tops_Top_1.pdf',

           'results/LAUREATE/near/standardized/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics_tops.csv',
           'results/LAUREATE/standardized/180_sec/BVP_aggregated_metrics_percentage_tops.csv',
           # Tops near / far of the attribute-only model
           'results/LAUREATE/near/standardized/180_sec/BVP_evaluation_metrics_tops_attributes.tex',
           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics_tops_attributes.tex',
           # Tops near / far of the combined model (attributes + PPG)
           'results/LAUREATE/near/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.tex',
           'results/LAUREATE/far/standardized/180_sec/BVP_evaluation_metrics_tops_static_attributes.tex',

           # Participant-level Top-k with bootstrap CIs
           'results/LAUREATE/1/standardized/180_sec/BVP_tops_participant_paired.tex',
           'results/Dryad/standardized/180_sec/BVP_tops_participant_paired.tex'
           

wildcard_constraints:
    percentage_data = '|'.join(map(str, percentages_data)),
    window_size_sec = '|'.join(map(str, window_sizes_sec)),
    scenario = 'near|far',
    model_type = '|'.join(model_types)

# Rule to clean and select events in LAURATE data
rule clean_and_select_events:
    input: course_01_events = laureate_path+'/course_01_events.csv', course_02_events = laureate_path+'/course_02_events.csv',
           attendance = laureate_path+'/participant_lecture_attendance.csv', e4 = laureate_path+'/e4-raw'
    params: select_events = config['select_events'], sensor = 'BVP', timezone = config['timezone']
    output: folder = temp(directory('data/LAUREATE/e4_filtered/'))
    log: log = 'logs/LAUREATE/clean_and_select_events.log'
    script: 'scripts/clean_and_select_events.py'

# Rule to add window ID for segmentation
rule add_window_id:
    input: folder = rules.clean_and_select_events.output.folder
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], n_minutes_to_remove = 5
    output: folder = temp(directory('data/LAUREATE/{window_size_sec}_sec/e4_segmented/'))
    script: 'scripts/add_window_id.py'
    
# Rule to add number of windows to each participant
rule add_number_of_windows:
    input: file = laureate_path+'/participant_lecture_attendance.csv', folder = rules.add_window_id.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/LAUREATE/{window_size_sec}_sec/participant_lecture_attendance_w_window.csv')
    script: 'scripts/add_number_of_windows.py'

# Rule to plot distribution of attendance for LAUREATE dataset
rule plot_distribution_attendance_LAUREATE:
    input: data = rules.add_number_of_windows.output.table
    output: plot = 'results/LAUREATE/{window_size_sec}_sec/distribution_attendance.pdf'
    script: 'scripts/plot_distribution_attendance_LAUREATE.py'

# Rule to pivot data for easier processing
rule pivot_file:
    input: folder = rules.add_window_id.output.folder
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP']
    output: folder = temp(directory('data/LAUREATE/{window_size_sec}_sec/e4_segmented_pivoted'))
    script: 'scripts/pivot_file.py'

# Rule to standardize the pivoted data
rule standardize_pivot_file:
    input: folder = rules.pivot_file.output.folder
    output: folder = temp(directory('data/{window_size_sec}_sec/e4_segmented_pivoted_standardized/'))
    script: 'scripts/standardize.py'

# Rule to concatenate all user files into one dataset
rule concat_files_users:
    input: folder = rules.pivot_file.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/LAUREATE/{window_size_sec}_sec/dataset_BVP.parquet')
    script: 'scripts/concat_files_users.py'

# Rule to concatenate all user files into one dataset standardized
rule concat_files_users_standardized:
    input: folder = rules.standardize_pivot_file.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/LAUREATE/{window_size_sec}_sec/dataset_standardized_BVP.parquet')
    script: 'scripts/concat_files_users.py'

# Rule to split groups and dates for the scenarios
rule split_groups_and_dates_scenarios:
    input: attendance = laureate_path+'/participant_lecture_attendance.csv', folder = rules.clean_and_select_events.output.folder
    params: seed = config['seeds'][0], n_seeds = len(config['seeds']), type_reduced_data = ''
    output: splits = temp('data/LAUREATE/{percentage_data}/splits.csv')
    script: 'scripts/split_groups_and_dates_scenarios.py'

# Rule to create pairs for training
rule create_pairs_training:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = True, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_training.log'
    script: 'scripts/create_pairs.py'

# Rule to shuffle pairs for training
rule shuffle_pairs_training:
    input: pairs = rules.create_pairs_training.output.table
    params: seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table_shuffled.parquet')
    run: pd.read_parquet(input.pairs).sample(frac=1, random_state=params.seed + 5).reset_index(drop=True).to_parquet(output.table)

# Rule to create pairs for the test set
rule create_pairs_test:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = False, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_test.log'
    script: 'scripts/create_pairs.py'

# Rule to create training dataset
rule create_training:
    input: pairs = rules.shuffle_pairs_training.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to create test dataset
rule create_test:
    input: pairs = rules.create_pairs_test.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to train CNN
rule training_CNN:
    input: training = rules.create_training.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], epochs = lambda w: config['epochs'][int(w.window_size_sec)],
            batch_size = config['batch_size'], learning_rate = config['learning_rate'],
            embedding_dim = config['embedding_dim'], device = config['device'],
            standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1, weight_decay = config['weight_decay'],
            size_chunk_dataset = config['size_chunk_dataset'], percentage_training = config['percentage_training']
    priority: 500
    output: model = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5'),
            info_model = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'), 
            validation_loss = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_unimodal_training_BVP.log'
    script: 'scripts/training.py'

# Rule to test CNN
rule test_CNN:
    input: model = rules.training_CNN.output.model, 
           info_model = rules.training_CNN.output.info_model, 
           test = rules.create_test.output.table
    priority: 500
    params: device = config['device'], size_chunk_dataset = config['size_chunk_dataset']
    output: preds = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    script: 'scripts/test.py'

# Rule to compute evaluation metrics for CNN
rule compute_evaluation_metrics_CNN:
    input: data = rules.test_CNN.output.preds
    priority: 500
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to extract features for ML on the training set
rule extract_features_training:
    input: data = rules.create_training.output.table
    params: type_of_features = config['type_of_features'], size_chunk_dataset = config['size_chunk_dataset'],
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_features_BVP.parquet')
    script: 'scripts/extract_features.py'

# Rule to extract features for ML on the test set
rule extract_features_test:
    input: data = rules.create_test.output.table
    params: type_of_features = config['type_of_features'], size_chunk_dataset = config['size_chunk_dataset'],
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_features_BVP.parquet')
    script: 'scripts/extract_features.py'

# Rule to train ML
rule training_ML:
    input: training = rules.extract_features_training.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1,
            percentage_training = config['percentage_training']
    output: model = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.txt'),
            info_model = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'),
            validation_loss = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    script: 'scripts/training_ML.py'

# Rule to test ML
rule test_ML:
    input: model = rules.training_ML.output.model,
           test = rules.extract_features_test.output.table
    output: preds = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    script: 'scripts/test_ML.py'

# Rule to compute evaluation metrics for ML
rule compute_evaluation_metrics_ML:
    input: data = rules.test_ML.output.preds
    priority: 500
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concatenate evaluation metrics
rule concat_evaluation_metrics:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv', window_size_sec = window_sizes_sec, seed_n = seed_ns, fold_n = folds, model_type=model_types, standardization=standardizations)
    output: table = temp('results/LAUREATE/{percentage_data}/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics
rule evaluation_metrics_CNN:
    input: data = rules.concat_evaluation_metrics.output.table
    # Appendix table on window size and standardization: mean ± standard deviation over the runs
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']", error = 'std'
    output: table = 'results/LAUREATE/{percentage_data}/BVP_evaluation_metrics.csv', latex = 'results/LAUREATE/{percentage_data}/BVP_evaluation_metrics.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to extract predictions for the test set per session
rule test_per_session_CNN:
    input: model = rules.training_CNN.output.model, 
           info_model = rules.training_CNN.output.info_model, 
           folder = lambda w: rules.pivot_file.output.folder if w.standardization == 'not_standardized' else rules.standardize_pivot_file.output.folder,
           attendance = rules.add_number_of_windows.output.table,
           splits = rules.split_groups_and_dates_scenarios.output.splits
    params: device = config['device'], sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session.py'

# Rule to evaluate test per session, per pairs of users and extract tops and tops percentage
rule eval_test_per_session_CNN:
    input: data = rules.test_per_session_CNN.output.preds
    params: tops = config['tops'], sensor = 'BVP', percentage_data = lambda w: w.percentage_data
    output: per_session = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_session.csv'),
            per_pairs = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_pairs.csv'),
            tops = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv'),
            tops_per_user = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops_per_user.csv')
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_aggregate_test_per_session_BVP.log'
    script: 'scripts/test_per_session_evaluation.py'

# Rule to compute evaluation metrics per session
rule compute_evaluation_metrics_per_session_CNN_all_pairs:
    input: data = rules.eval_test_per_session_CNN.output.per_session
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to compute evaluation metrics per window all possible pairs
rule compute_evaluation_metrics_per_window_CNN:
    input: data = rules.test_per_session_CNN.output.preds
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per window all possible pairs
rule concat_evaluation_metrics_per_window_CNN_all_pairs:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_window.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per window all possible pairs
rule evaluation_metrics_per_window_CNN_all_pairs:
    input: data = rules.concat_evaluation_metrics_per_window_CNN_all_pairs.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute confusion matrix all possible pairs
rule compute_confusion_matrix_CNN_all_pairs:
    input: data = rules.test_per_session_CNN.output.preds
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_all_pairs.csv'),
            raw = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_raw_all_pairs.csv')
    script: 'scripts/compute_confusion_matrix.py'

# Rule to concat confusion matrices all possible pairs
rule concat_confusion_matrix_CNN_all_pairs:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_raw_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_confusion_matrix_all_pairs.csv'
    run: pd.concat([pd.read_csv(x, index_col=0) for x in input]).groupby(level=0)[['Different', 'Same']].sum().reset_index().set_index('index').rename_axis(None).reindex(sorted(['Different', 'Same']), axis=1).to_csv(output[0])

# Rule plot aggregated confusion matrix all possible pairs
rule plot_aggregated_confusion_matrix_all_pairs:
    input: data = rules.concat_confusion_matrix_CNN_all_pairs.output.table
    output: plot = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_confusion_matrix_all_pairs.pdf'
    script: 'scripts/plot_confusion_matrix_w_percentage.py'

# Rule to concat evaluation metrics per session
rule concat_evaluation_metrics_per_session_CNN:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_session.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per session
rule evaluation_metrics_per_session_CNN:
    input: data = rules.concat_evaluation_metrics_per_session_CNN.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute evaluation metrics per users pairs
rule compute_evaluation_metrics_per_pairs_CNN:
    input: data = rules.eval_test_per_session_CNN.output.per_pairs
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per users pairs
rule concat_evaluation_metrics_per_pairs_CNN:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_pairs.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per users pairs
rule evaluation_metrics_per_pairs_CNN:
    input: data = rules.concat_evaluation_metrics_per_pairs_CNN.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concat tops
rule concat_evaluation_metrics_tops_CNN:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops
rule evaluation_metrics_tops_CNN:
    input: data = rules.concat_evaluation_metrics_tops_CNN.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to extract features for ML on all the files
rule extract_features_files_ML:
    input: folder = lambda w: rules.pivot_file.output.folder if w.standardization == 'not_standardized' else rules.standardize_pivot_file.output.folder,
           attendance = rules.add_number_of_windows.output.table
    params: type_of_features = config['type_of_features'], sensor = 'BVP',
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: folder = temp(directory('data/LAUREATE/{standardization}/features_ML/{window_size_sec}_sec/'))
    script: 'scripts/extract_features_files.py'


# Rule to extract predictions for the test set per session
rule test_per_session_ML:
    input: model = rules.training_ML.output.model, 
           info_model = rules.training_ML.output.info_model, 
           folder = rules.extract_features_files_ML.output.folder,
           attendance = rules.add_number_of_windows.output.table,
           splits = rules.split_groups_and_dates_scenarios.output.splits
    params: sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session_ML.py'

# Rule to evaluate test per session, per pairs of users and extract tops and tops percentage
rule eval_test_per_session_ML:
    input: data = rules.test_per_session_ML.output.preds
    params: model_name = 'XGBoost', tops = config['tops'], sensor = 'BVP', percentage_data = lambda w: w.percentage_data
    output: per_session = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_session.csv'),
            per_pairs = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_pairs.csv'),
            tops = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv'),
            tops_per_user = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops_per_user.csv')
    log: log = 'logs/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_aggregate_test_per_session_BVP.log'
    script: 'scripts/test_per_session_evaluation.py'

# Rule to compute evaluation metrics per session
rule compute_evaluation_metrics_per_session_ML_all_pairs:
    input: data = rules.eval_test_per_session_ML.output.per_session
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to compute evaluation metrics per window all possible pairs
rule compute_evaluation_metrics_per_window_ML:
    input: data = rules.test_per_session_ML.output.preds
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per window all possible pairs
rule concat_evaluation_metrics_per_window_ML_all_pairs:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_window.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per window all possible pairs
rule evaluation_metrics_per_window_ML_all_pairs:
    input: data = rules.concat_evaluation_metrics_per_window_ML_all_pairs.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concat evaluation metrics per session
rule concat_evaluation_metrics_per_session_ML:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_session.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per session
rule evaluation_metrics_per_session_ML:
    input: data = rules.concat_evaluation_metrics_per_session_ML.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute evaluation metrics per users pairs
rule compute_evaluation_metrics_per_pairs_ML:
    input: data = rules.eval_test_per_session_ML.output.per_pairs
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per users pairs
rule concat_evaluation_metrics_per_pairs_ML:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_pairs.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per users pairs
rule evaluation_metrics_per_pairs_ML:
    input: data = rules.concat_evaluation_metrics_per_pairs_ML.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concat tops
rule concat_evaluation_metrics_tops_ML:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops
rule evaluation_metrics_tops_ML:
    input: data = rules.concat_evaluation_metrics_tops_ML.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops per static attributes (attribute-only model).
rule compute_tops_static_attributes_LAUREATE:
    input: demographics = laureate_path + '/demographics.csv',
           predictions = rules.test_per_session_CNN.output.preds
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_LAUREATE']
    output: tops_per_user = temp('results/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes.csv')
    script: 'scripts/static_attributes_assessment_top_LAUREATE.py'

# Rule to concat tops per static attributes
rule concat_evaluation_metrics_tops_static_attributes_LAUREATE:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops
rule evaluation_metrics_tops_static_attributes_LAUREATE:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_LAUREATE.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops per static attributes CNN
rule compute_tops_static_attributes_LAUREATE_CNN:
    input: demographics = laureate_path + '/demographics.csv',
           predictions = rules.test_per_session_CNN.output.preds
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_LAUREATE']
    output: tops_per_user = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_CNN.csv')
    script: 'scripts/static_attributes_assessment_top_w_model.py'

# Rule to concat tops per static attributes CNN
rule concat_evaluation_metrics_tops_static_attributes_LAUREATE_CNN:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_CNN.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes_w_CNN.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops CNN
rule evaluation_metrics_tops_static_attributes_LAUREATE_CNN:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_LAUREATE_CNN.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops per static attributes ML
rule compute_tops_static_attributes_LAUREATE_ML:
    input: demographics = laureate_path + '/demographics.csv',
           predictions = rules.test_per_session_ML.output.preds
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_LAUREATE']
    output: tops_per_user = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_ML.csv')
    script: 'scripts/static_attributes_assessment_top_w_model.py'

# Rule to concat tops per static attributes ML
rule concat_evaluation_metrics_tops_static_attributes_LAUREATE_ML:
    input: data = expand('results/LAUREATE/{{percentage_data}}/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_ML.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes_w_ML.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops ML
rule evaluation_metrics_tops_static_attributes_LAUREATE_ML:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_LAUREATE_ML.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.csv', latex = 'results/LAUREATE/{percentage_data}/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.tex'
    script: 'scripts/create_table_evaluation.py'

# Split groups and dates for the scenarios with changing overlap users
rule split_groups_and_dates_scenarios_overlap:
    input: attendance = laureate_path+'/participant_lecture_attendance.csv', folder = rules.clean_and_select_events.output.folder
    params: seed = config['seeds'][0], n_seeds = len(config['seeds']), type_reduced_data = ''
    output: splits = temp('data/LAUREATE/overlap_{overlap}/{percentage_data}/splits.csv')
    script: 'scripts/split_groups_and_dates_scenarios_overlap.py'

# Rule to create pairs for training with changing overlap users
rule create_pairs_training_overlap:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_overlap.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = True, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/overlap_{overlap}/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/overlap_{overlap}/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_training.log'
    script: 'scripts/create_pairs.py'

# Rule to shuffle pairs for training with changing overlap users
rule shuffle_pairs_training_overlap:
    input: pairs = rules.create_pairs_training_overlap.output.table
    params: seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/overlap_{overlap}/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table_shuffled.parquet')
    run: pd.read_parquet(input.pairs).sample(frac=1, random_state=params.seed + 5).reset_index(drop=True).to_parquet(output.table)

# Rule to create training dataset with changing overlap users
rule create_training_overlap:
    input: pairs = rules.shuffle_pairs_training_overlap.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'))
    log: log = 'logs/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to create pairs for test set with changing overlap users
rule create_pairs_test_overlap:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_overlap.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = False, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/overlap_{overlap}/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/overlap_{overlap}/{percentage_data}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_test.log'
    script: 'scripts/create_pairs.py'

# Rule to create test dataset with changing overlap users
rule create_test_overlap:
    input: pairs = rules.create_pairs_test_overlap.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.parquet'))
    log: log = 'logs/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to train CNN with changing overlap users
rule training_CNN_overlap:
    input: training = rules.create_training_overlap.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], epochs = lambda w: config['epochs'][int(w.window_size_sec)],
            batch_size = config['batch_size'], learning_rate = config['learning_rate'],
            embedding_dim = config['embedding_dim'], device = config['device'],
            standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1, weight_decay = config['weight_decay'],
            size_chunk_dataset = config['size_chunk_dataset'], percentage_training = config['percentage_training']
    priority: 500
    output: model = temp('models/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5'),
            info_model = temp('models/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'), 
            validation_loss = temp('models/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    log: log = 'logs/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_unimodal_training_BVP.log'
    script: 'scripts/training.py'

# Rule to test CNN with changing overlap users
rule test_CNN_overlap:
    input: model = rules.training_CNN_overlap.output.model, 
           info_model = rules.training_CNN_overlap.output.info_model, 
           test = rules.create_test_overlap.output.table
    priority: 500
    params: device = config['device'], size_chunk_dataset = config['size_chunk_dataset']
    output: preds = temp('models/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    script: 'scripts/test.py'

# Rule to compute evaluation metrics for CNN with changing overlap users
rule compute_evaluation_metrics_CNN_overlap:
    input: data = rules.test_CNN_overlap.output.preds
    priority: 500
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

rule concat_evaluation_metrics_overlap_over_seed:
    input: data = expand('results/LAUREATE/overlap_{{overlap}}/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv', seed_n = seed_ns, fold_n = [0])
    output: table = temp('results/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule add column overlap
rule add_column_overlap:
    input: data = rules.concat_evaluation_metrics_overlap_over_seed.output.table
    params: overlap = lambda w: w.overlap
    output: table = temp('results/LAUREATE/overlap_{overlap}/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv')
    run: pd.read_csv(input.data).assign(overlap=params.overlap).to_csv(output.table, index=False)

# Rule to concatenate evaluation metrics
rule concat_evaluation_metrics_overlap:
    input: data = expand('results/LAUREATE/overlap_{overlap}/{{percentage_data}}/{{standardization}}/CNN/{{window_size_sec}}_sec/BVP_aggregated_metrics_w_column.csv', overlap = overlaps)
    output: table = temp('results/LAUREATE/overlap/{percentage_data}/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics for CNN with changing overlap users
rule evaluation_metrics_CNN_overlap:
    input: data = rules.concat_evaluation_metrics_overlap.output.table
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'overlap']"
    output: table = 'results/LAUREATE/overlap/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics.csv', latex = 'results/LAUREATE/overlap/{percentage_data}/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to split groups and dates for changing the amount of data by keeping dataset A and dataset B near
rule split_groups_and_dates_scenarios_near:
    input: attendance = laureate_path+'/participant_lecture_attendance.csv', folder = rules.clean_and_select_events.output.folder
    params: seed = config['seeds'][0], n_seeds = len(config['seeds']), type_reduced_data = 'near'
    output: splits = temp('data/LAUREATE/{percentage_data}_near/splits.csv')
    script: 'scripts/split_groups_and_dates_scenarios.py' 

# Rule to create pairs for training with changing the amount of data by keeping dataset A and dataset B near
rule create_pairs_training_near:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_near.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = True, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}_near/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}_near/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_training.log'
    script: 'scripts/create_pairs.py'

# Rule to shuffle pairs for training with changing the amount of data by keeping dataset A and dataset B near
rule shuffle_pairs_training_near:
    input: pairs = rules.create_pairs_training_near.output.table
    params: seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}_near/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table_shuffled.parquet')
    run: pd.read_parquet(input.pairs).sample(frac=1, random_state=params.seed + 5).reset_index(drop=True).to_parquet(output.table)

# Rule to create training dataset with changing the amount of data by keeping dataset A and dataset B near
rule create_training_near:
    input: pairs = rules.shuffle_pairs_training_near.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}_near/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}_near/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to create pairs for test set with changing the amount of data by keeping dataset A and dataset B near
rule create_pairs_test_near:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_near.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = False, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}_near/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}_near/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_test.log'
    script: 'scripts/create_pairs.py'

# Rule to create test dataset with changing the amount of data by keeping dataset A and dataset B near
rule create_test_near:
    input: pairs = rules.create_pairs_test_near.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}_near/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}_near/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to train CNN with changing the amount of data by keeping dataset A and dataset B near
rule training_CNN_near:
    input: training = rules.create_training_near.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], epochs = lambda w: config['epochs'][int(w.window_size_sec)],
            batch_size = config['batch_size'], learning_rate = config['learning_rate'],
            embedding_dim = config['embedding_dim'], device = config['device'],
            standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1, weight_decay = config['weight_decay'],
            size_chunk_dataset = config['size_chunk_dataset'], percentage_training = config['percentage_training']
    priority: 500
    output: model = temp('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5'),
            info_model = temp('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'), 
            validation_loss = temp('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_unimodal_training_BVP.log'
    script: 'scripts/training.py'

# Rule to test CNN with changing the amount of data by keeping dataset A and dataset B near
rule test_CNN_near:
    input: model = rules.training_CNN_near.output.model, 
           info_model = rules.training_CNN_near.output.info_model, 
           test = rules.create_test_near.output.table
    priority: 500
    params: device = config['device'], size_chunk_dataset = config['size_chunk_dataset']
    output: preds = temp('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    script: 'scripts/test.py'

# Rule to compute evaluation metrics for CNN with changing the amount of data by keeping dataset A and dataset B near
rule compute_evaluation_metrics_CNN_near:
    input: data = reuse_full_data('models/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    priority: 500
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics for CNN with changing the amount of data by keeping dataset A and dataset B near
rule concat_evaluation_metrics_near_over_seed_fold:
    input: data = expand('results/LAUREATE/{{percentage_data}}_near/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to add column percentage data near
rule add_column_near:
    input: data = rules.concat_evaluation_metrics_near_over_seed_fold.output.table
    params: percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}_near/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv')
    run: pd.read_csv(input.data).assign(percentage_data=params.percentage_data).to_csv(output.table, index=False)

# Rule to concatenate evaluation metrics
rule concat_evaluation_metrics_near:
    input: data = expand('results/LAUREATE/{percentage_data}_near/{{standardization}}/CNN/{{window_size_sec}}_sec/BVP_aggregated_metrics_w_column.csv', percentage_data = percentages_data)
    output: table = temp('results/LAUREATE/near/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create evaluation metrics table for CNN with changing the amount of data by keeping dataset A and dataset B near
rule evaluation_metrics_CNN_near:
    input: data = rules.concat_evaluation_metrics_near.output.table
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'Percentage_data']"
    output: table = 'results/LAUREATE/near/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics.csv', latex = 'results/LAUREATE/near/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to split groups and dates for the scenarios with changing the amount of data by keeping dataset A and dataset B far
rule split_groups_and_dates_scenarios_far:
    input: attendance = laureate_path+'/participant_lecture_attendance.csv', folder = rules.clean_and_select_events.output.folder
    params: seed = config['seeds'][0], n_seeds = len(config['seeds']), type_reduced_data = 'middle'
    output: splits = temp('data/LAUREATE/{percentage_data}_far/splits.csv')
    script: 'scripts/split_groups_and_dates_scenarios.py'

# Rule to create pairs for training with changing the amount of data by keeping dataset A and dataset B far
rule create_pairs_training_far:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_far.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = True, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}_far/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}_far/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_training.log'
    script: 'scripts/create_pairs.py'

# Rule to shuffle pairs for training with changing the amount of data by keeping dataset A and dataset B far
rule shuffle_pairs_training_far:
    input: pairs = rules.create_pairs_training_far.output.table
    params: seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}_far/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table_shuffled.parquet')
    run: pd.read_parquet(input.pairs).sample(frac=1, random_state=params.seed + 5).reset_index(drop=True).to_parquet(output.table)

# Rule to create training dataset with changing the amount of data by keeping dataset A and dataset B far
rule create_training_far:
    input: pairs = rules.shuffle_pairs_training_far.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}_far/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}_far/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to create pairs for test set with changing the amount of data by keeping dataset A and dataset B far
rule create_pairs_test_far:
    input: attendance = rules.add_number_of_windows.output.table, splits = rules.split_groups_and_dates_scenarios_far.output.splits
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = False, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/LAUREATE/{percentage_data}_far/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_pairs_look_up_table.parquet')
    log: log = 'logs/LAUREATE/{percentage_data}_far/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_test.log'
    script: 'scripts/create_pairs.py'

# Rule to create test dataset with changing the amount of data by keeping dataset A and dataset B far
rule create_test_far:
    input: pairs = rules.create_pairs_test_far.output.table, data = lambda w: rules.concat_files_users.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/LAUREATE/{percentage_data}_far/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.parquet'))
    log: log = 'logs/LAUREATE/{percentage_data}_far/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_BVP.log'
    script: 'scripts/create_dataset.py'

# Rule to train CNN with changing the amount of data by keeping dataset A and dataset B far
rule training_CNN_far:
    input: training = rules.create_training_far.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], epochs = lambda w: config['epochs'][int(w.window_size_sec)],
            batch_size = config['batch_size'], learning_rate = config['learning_rate'],
            embedding_dim = config['embedding_dim'], device = config['device'],
            standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1, weight_decay = config['weight_decay'],
            size_chunk_dataset = config['size_chunk_dataset'], percentage_training = config['percentage_training']
    priority: 500
    output: model = temp('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5'),
            info_model = temp('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'), 
            validation_loss = temp('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_unimodal_training_BVP.log'
    script: 'scripts/training.py'

# Rule to test CNN with changing the amount of data by keeping dataset A and dataset B far
rule test_CNN_far:
    input: model = rules.training_CNN_far.output.model, 
           info_model = rules.training_CNN_far.output.info_model, 
           test = rules.create_test_far.output.table
    priority: 500
    params: device = config['device'], size_chunk_dataset = config['size_chunk_dataset']
    output: preds = temp('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    script: 'scripts/test.py'

# Rule to compute evaluation metrics for CNN with changing the amount of data by keeping dataset A and dataset B far
rule compute_evaluation_metrics_CNN_far:
    input: data = reuse_full_data('models/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_preds_BVP.csv')
    priority: 500
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics for CNN with changing the amount of data by keeping dataset A and dataset B far
rule concat_evaluation_metrics_far_over_seed_fold:
    input: data = expand('results/LAUREATE/{{percentage_data}}_far/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to add column percentage data far
rule add_column_far:
    input: data = rules.concat_evaluation_metrics_far_over_seed_fold.output.table
    params: percentage_data = lambda w: w.percentage_data
    output: table = temp('results/LAUREATE/{percentage_data}_far/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv')
    run: pd.read_csv(input.data).assign(percentage_data=params.percentage_data).to_csv(output.table, index=False)

# Rule to concatenate evaluation metrics
rule concat_evaluation_metrics_far:
    input: data = expand('results/LAUREATE/{percentage_data}_far/{{standardization}}/CNN/{{window_size_sec}}_sec/BVP_aggregated_metrics_w_column.csv', percentage_data = percentages_data)
    output: table = temp('results/LAUREATE/far/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics.csv')
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create evaluation metrics table for CNN with changing the amount of data by keeping dataset A and dataset B far
rule evaluation_metrics_CNN_far:
    input: data = rules.concat_evaluation_metrics_far.output.table
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'Percentage_data']"
    output: table = 'results/LAUREATE/far/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics.csv', latex = 'results/LAUREATE/far/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to add column type reduced data near
rule add_column_type_near_for_percentage:
    input: data = rules.concat_evaluation_metrics_near.output.table
    output: table = temp('results/LAUREATE/near/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv')
    run: pd.read_csv(input.data).assign(type='Datasets close').to_csv(output.table, index=False)

# Rule to add column type reduced data far
rule add_column_type_far_for_percentage:
    input: data = rules.concat_evaluation_metrics_far.output.table
    output: table = temp('results/LAUREATE/far/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv')
    run: pd.read_csv(input.data).assign(type='Datasets far').to_csv(output.table, index=False)

# Rule to concatenate evaluation metrics far and near
rule concat_evaluation_metrics_near_far:
    input: data = ['results/LAUREATE/near/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv','results/LAUREATE/far/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_w_column.csv']
    output: table = 'results/LAUREATE/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_percentage.csv'
    priority: 500
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to plot change in performance with the amount of data
rule plot_performance_with_percentage_data:
    input: data = rules.concat_evaluation_metrics_near_far.output.table
    params: n_max_session = 52
    output: plot = 'results/LAUREATE/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_percentage_{metric}.pdf'
    script: 'scripts/plot_performance_with_percentage_data.py'

#### TOP-K WITH CHANGING THE AMOUNT OF DATA (scenario = near | far) ####
# The SNN reuses the models of training_CNN_near / training_CNN_far; XGBoost is trained here on the same training pairs.
# Rule to extract predictions for the test set per session for CNN with changing the amount of data
rule test_per_session_CNN_scenario:
    input: model = 'models/LAUREATE/{percentage_data}_{scenario}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5',
           info_model = 'models/LAUREATE/{percentage_data}_{scenario}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv',
           folder = lambda w: rules.pivot_file.output.folder if w.standardization == 'not_standardized' else rules.standardize_pivot_file.output.folder,
           attendance = rules.add_number_of_windows.output.table,
           splits = 'data/LAUREATE/{percentage_data}_{scenario}/splits.csv'
    params: device = config['device'], sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}_{scenario}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session.py'

# Rule to extract features for ML on the training set with changing the amount of data
rule extract_features_training_scenario:
    input: data = 'data/LAUREATE/{percentage_data}_{scenario}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'
    params: type_of_features = config['type_of_features'], size_chunk_dataset = config['size_chunk_dataset'],
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: table = temp('data/LAUREATE/{percentage_data}_{scenario}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_features_BVP.parquet')
    script: 'scripts/extract_features.py'

# Rule to train ML with changing the amount of data
rule training_ML_scenario:
    input: training = rules.extract_features_training_scenario.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1,
            percentage_training = config['percentage_training']
    output: model = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.txt'),
            info_model = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'),
            validation_loss = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    script: 'scripts/training_ML.py'

# Rule to extract predictions for the test set per session for ML with changing the amount of data
rule test_per_session_ML_scenario:
    input: model = rules.training_ML_scenario.output.model,
           info_model = rules.training_ML_scenario.output.info_model,
           folder = rules.extract_features_files_ML.output.folder,
           attendance = rules.add_number_of_windows.output.table,
           splits = 'data/LAUREATE/{percentage_data}_{scenario}/splits.csv'
    params: sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/LAUREATE/{percentage_data}_{scenario}/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session_ML.py'

# Rule to extract tops for CNN and ML with changing the amount of data
rule eval_test_per_session_scenario:
    input: data = reuse_full_data('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    params: model_name = lambda w: 'SNN' if w.model_type == 'CNN' else 'XGBoost', tops = config['tops'], sensor = 'BVP', percentage_data = lambda w: w.percentage_data
    output: per_session = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_session.csv'),
            per_pairs = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_pairs.csv'),
            tops = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv'),
            tops_per_user = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops_per_user.csv')
    log: log = 'logs/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_aggregate_test_per_session_BVP.log'
    script: 'scripts/test_per_session_evaluation.py'

# Rule to concat tops over seeds, folds, percentages of data and models
rule concat_evaluation_metrics_tops_scenario:
    input: data = expand('results/LAUREATE/{percentage_data}_{{scenario}}/{{standardization}}/{model_type}/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv', percentage_data = percentages_data, model_type = model_types, seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create tops table with changing the amount of data (Tables near / far)
rule evaluation_metrics_tops_scenario:
    input: data = rules.concat_evaluation_metrics_tops_scenario.output.table
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'Percentage_data']"
    output: table = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops.csv', latex = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops of the combined model (attributes + PPG) per scenario (near / far), seed and fold
rule compute_tops_static_attributes_scenario:
    input: demographics = laureate_path + '/demographics.csv',
           predictions = reuse_full_data('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    params: percentage_data = lambda w: w.percentage_data, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_LAUREATE']
    output: tops_per_user = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{model_type}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_static_attributes_w_model.csv')
    script: 'scripts/static_attributes_assessment_top_w_model.py'

# Rule to concat tops of the combined model over seeds, folds, percentages of data and models
rule concat_evaluation_metrics_tops_static_attributes_scenario:
    input: data = expand('results/LAUREATE/{percentage_data}_{{scenario}}/{{standardization}}/{model_type}/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_static_attributes_w_model.csv', percentage_data = percentages_data, model_type = model_types, seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes.csv')
    # The script labels every model 'Static': name the combined model after the PPG model in the path
    run: pd.concat([pd.read_csv(x).assign(Model = 'Attr. + SNN' if '/CNN/' in x else 'Attr. + XGBoost') for x in input]).to_csv(output[0], index=False)

# Rule to create the tops table of the combined model with changing the amount of data (Tables near / far)
rule evaluation_metrics_tops_static_attributes_scenario:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_scenario.output.table
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'Percentage_data']"
    output: table = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.csv', latex = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops of the attribute-only model per scenario (near / far), seed and fold,
# on the same targets and candidate pool as the PPG and combined models
rule compute_tops_attributes_scenario:
    input: demographics = laureate_path + '/demographics.csv',
           predictions = reuse_full_data('models/LAUREATE/{percentage_data}_{scenario}/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    params: percentage_data = lambda w: w.percentage_data, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_LAUREATE']
    output: tops_per_user = temp('results/LAUREATE/{percentage_data}_{scenario}/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_attributes.csv')
    script: 'scripts/static_attributes_assessment_top_LAUREATE.py'

# Rule to concat tops of the attribute-only model over seeds, folds and percentages of data
rule concat_evaluation_metrics_tops_attributes_scenario:
    input: data = expand('results/LAUREATE/{percentage_data}_{{scenario}}/{{standardization}}/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_attributes.csv', percentage_data = percentages_data, seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops_attributes.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create the tops table of the attribute-only model with changing the amount of data
# (n_B and n_AB are also reported, as mean ± standard error over the runs)
rule evaluation_metrics_tops_attributes_scenario:
    input: data = rules.concat_evaluation_metrics_tops_attributes_scenario.output.table
    params: dict_scoring = str({**{f'Top_{i}': [] for i in config['tops']}, 'n_B': [], 'n_AB': []}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization', 'Percentage_data']"
    output: table = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_attributes.csv', latex = 'results/LAUREATE/{scenario}/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_attributes.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concatenate tops near and far for the plot
rule concat_evaluation_metrics_tops_near_far:
    input: near = 'results/LAUREATE/near/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv',
           far = 'results/LAUREATE/far/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv'
    output: table = 'results/LAUREATE/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_percentage_tops.csv'
    run: pd.concat([pd.read_csv(input.near).assign(type='Datasets close'), pd.read_csv(input.far).assign(type='Datasets far')]).to_csv(output.table, index=False)

# Rule to plot change in tops with the amount of data
rule plot_tops_with_percentage_data:
    input: data = rules.concat_evaluation_metrics_tops_near_far.output.table
    params: n_max_session = 52
    output: plot = 'results/LAUREATE/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_percentage_tops_{metric}.pdf'
    script: 'scripts/plot_performance_with_percentage_data.py'

#### DRYAD DATASET ####
# https://datadryad.org/stash/dataset/doi:10.5061/dryad.5hqbzkh6f
# Rule to create attendance file for Dryad dataset
rule create_attendance_file_Dryad:
    input: folder = dryad_path 
    output: table = temp('data/Dryad/attendance.csv')
    script: 'scripts/create_attendance_file_Dryad.py'

# Rule to clean data for Dryad dataset
rule clean_data_Dryad:
    input: attendance = rules.create_attendance_file_Dryad.output.table, folder = dryad_path
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP']
    output: folder = temp(directory('data/Dryad/clean_data'))
    log: log = 'logs/Dryad/clean_data.log'
    script: 'scripts/clean_data_Dryad.py'

# Rule to plot distribution of attendance for Dryad dataset
rule plot_distribution_attendance_Dryad:
    input: data = rules.create_attendance_file_Dryad.output.table
    output: plot = 'results/Dryad/distribution_attendance.pdf'
    script: 'scripts/plot_distribution_attendance_Dryad.py'

# Rule add window id for Dryad dataset
rule add_window_id_Dryad:
    input: folder = rules.clean_data_Dryad.output.folder
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], n_minutes_to_remove = 5
    output: folder = temp(directory('data/Dryad/{window_size_sec}_sec/e4_segmented/'))
    script: 'scripts/add_window_id.py'

# Rule to add number of windows to each participant for Dryad dataset
rule add_number_of_windows_Dryad:
    input: file = rules.create_attendance_file_Dryad.output.table, folder = rules.add_window_id_Dryad.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/Dryad/{window_size_sec}_sec/attendance_w_window.csv')
    script: 'scripts/add_number_of_windows.py'

# Rule to pivot data for Dryad dataset
rule pivot_file_Dryad:
    input: folder = rules.add_window_id_Dryad.output.folder
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP']
    output: folder = temp(directory('data/Dryad/{window_size_sec}_sec/e4_segmented_pivoted'))
    script: 'scripts/pivot_file.py'

# Rule to standardize data for Dryad dataset
rule standardize_pivot_file_Dryad:
    input: folder = rules.pivot_file_Dryad.output.folder
    output: folder = temp(directory('data/Dryad/{window_size_sec}_sec/e4_segmented_pivoted_standardized'))
    script: 'scripts/standardize.py'

# Rule to concat files for Dryad dataset
rule concat_files_users_Dryad:
    input: folder = rules.pivot_file_Dryad.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/Dryad/{window_size_sec}_sec/concat_files_users.csv')
    script: 'scripts/concat_files_users.py'

# Rule to concat files standardized for Dryad dataset
rule concat_files_users_standardized_Dryad:
    input: folder = rules.standardize_pivot_file_Dryad.output.folder
    params: sensor = 'BVP'
    output: table = temp('data/Dryad/{window_size_sec}_sec/concat_files_users_standardized.csv')
    script: 'scripts/concat_files_users.py'

# Rule split groups and dates for Dryad dataset
rule create_pairs_training_Dryad:
    input: attendance = rules.add_number_of_windows_Dryad.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], training = True, size_chunk_pairs = config['size_chunk_pairs'],
            n_pairs = config['n_pairs'], test_balance = False
    output: table = temp('data/Dryad/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table.parquet')
    log: log = 'logs/Dryad/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_create_pairs_training.log'
    script: 'scripts/create_pairs_Dryad.py'

# Rule to shuffle pairs for training for Dryad dataset
rule shuffle_pairs_training_Dryad:
    input: pairs = rules.create_pairs_training_Dryad.output.table
    params: seed = config['seeds'][0]
    output: table = temp('data/Dryad/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_pairs_look_up_table_shuffled.parquet')
    run: pd.read_parquet(input.pairs).sample(frac=1, random_state=params.seed + 5).reset_index(drop=True).to_parquet(output.table)

# Rule to create training dataset for Dryad dataset
rule create_training_Dryad:
    input: pairs = rules.shuffle_pairs_training_Dryad.output.table, data = lambda w: rules.concat_files_users_Dryad.output.table if w.standardization ==  'not_standardized' else rules.concat_files_users_standardized_Dryad.output.table
    params: sensor = 'BVP', sampling_rate = config['sampling_rate_E4_BVP'], size_chunk_dataset = config['size_chunk_dataset']
    output: table = temp(directory('data/Dryad/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.parquet'))
    log: log = 'logs/Dryad/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_BVP.log'
    script: 'scripts/create_dataset.py'


# Rule to train CNN for Dryad dataset
rule training_CNN_Dryad:
    input: training = rules.create_training_Dryad.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], epochs = lambda w: config['epochs'][int(w.window_size_sec)],
            batch_size = config['batch_size'], learning_rate = config['learning_rate'],
            embedding_dim = config['embedding_dim'], device = config['device'],
            standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1, weight_decay = config['weight_decay'],
            size_chunk_dataset = config['size_chunk_dataset'], percentage_training = config['percentage_training']
    priority: 500
    output: model = temp('models/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.hdf5'),
            info_model = temp('models/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'), 
            validation_loss = temp('models/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    log: log = 'logs/Dryad/{standardization}/CNN/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_unimodal_training_BVP.log'
    script: 'scripts/training.py'

# Rule to extract predictions for the test set per session Dryad
rule test_per_session_CNN_Dryad:
    input: model = rules.training_CNN_Dryad.output.model, 
           info_model = rules.training_CNN_Dryad.output.info_model, 
           folder = lambda w: rules.pivot_file_Dryad.output.folder if w.standardization == 'not_standardized' else rules.standardize_pivot_file_Dryad.output.folder,
           attendance = rules.add_number_of_windows_Dryad.output.table
    params: device = config['device'], sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session_Dryad.py'

# Rule to evaluate test per session, per pairs of users and extract tops and tops percentage Dryad
rule eval_test_per_session_CNN_Dryad:
    input: data = rules.test_per_session_CNN_Dryad.output.preds
    params: tops = config['tops'], sensor = 'BVP', percentage_data = 1
    output: per_session = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_session.csv'),
            per_pairs = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_pairs.csv'),
            tops = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv'),
            tops_per_user = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops_per_user.csv')
    log: log = 'logs/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_aggregate_test_per_session_BVP.log'
    script: 'scripts/test_per_session_evaluation.py'

# Rule to compute evaluation metrics per session Dryad
rule compute_evaluation_metrics_per_session_CNN_all_pairs_Dryad:
    input: data = rules.eval_test_per_session_CNN_Dryad.output.per_session
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to compute evaluation metrics per window all possible pairs Dryad
rule compute_evaluation_metrics_per_window_CNN_Dryad:
    input: data = rules.test_per_session_CNN_Dryad.output.preds
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per window all possible pairs Dryad
rule concat_evaluation_metrics_per_window_CNN_all_pairs_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_window.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per window all possible pairs Dryad
rule evaluation_metrics_per_window_CNN_all_pairs_Dryad:
    input: data = rules.concat_evaluation_metrics_per_window_CNN_all_pairs_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.csv', latex = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute confusion matrix all possible pairs Dryad
rule compute_confusion_matrix_CNN_all_pairs_Dryad:
    input: data = rules.test_per_session_CNN_Dryad.output.preds
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_all_pairs.csv'),
            raw = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_raw_all_pairs.csv')
    script: 'scripts/compute_confusion_matrix.py'

# Rule to concat confusion matrices all possible pairs Dryad
rule concat_confusion_matrix_CNN_all_pairs_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_confusion_matrix_BVP_raw_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_confusion_matrix_all_pairs.csv'
    run: pd.concat([pd.read_csv(x, index_col=0) for x in input]).groupby(level=0)[['Different', 'Same']].sum().reset_index().set_index('index').rename_axis(None).reindex(sorted(['Different', 'Same']), axis=1).to_csv(output[0])

# Rule plot aggregated confusion matrix all possible pairs Dryad
rule plot_aggregated_confusion_matrix_all_pairs_Dryad:
    input: data = rules.concat_confusion_matrix_CNN_all_pairs_Dryad.output.table
    output: plot = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_confusion_matrix_all_pairs.pdf'
    script: 'scripts/plot_confusion_matrix_w_percentage.py'

# Rule to concat evaluation metrics per session Dryad
rule concat_evaluation_metrics_per_session_CNN_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_session.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per session Dryad
rule evaluation_metrics_per_session_CNN_Dryad:
    input: data = rules.concat_evaluation_metrics_per_session_CNN_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.csv', latex = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute evaluation metrics per users pairs Dryad
rule compute_evaluation_metrics_per_pairs_CNN_Dryad:
    input: data = rules.eval_test_per_session_CNN_Dryad.output.per_pairs
    params: model_name = 'SNN', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per users pairs Dryad
rule concat_evaluation_metrics_per_pairs_CNN_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_per_pairs.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per users pairs Dryad
rule evaluation_metrics_per_pairs_CNN_Dryad:
    input: data = rules.concat_evaluation_metrics_per_pairs_CNN_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.csv', latex = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concat tops Dryad
rule concat_evaluation_metrics_tops_CNN_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops Dryad
rule evaluation_metrics_tops_CNN_Dryad:
    input: data = rules.concat_evaluation_metrics_tops_CNN_Dryad.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops.csv', latex = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to extract features for ML on the training set of Dryad
rule extract_features_training_Dryad:
    input: data = rules.create_training_Dryad.output.table
    params: type_of_features = config['type_of_features'], size_chunk_dataset = config['size_chunk_dataset'],
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: table = temp('data/Dryad/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_features_BVP.parquet')
    script: 'scripts/extract_features.py'

# Rule to train ML model on the training set of Dryad
rule training_ML_Dryad:
    input: training = rules.extract_features_training_Dryad.output.table
    params: seed = lambda w: config['seeds'][int(w.seed_n)], standardize = lambda w: 0 if w.standardization == 'not_standardized' else 1,
            percentage_training = '1'
    output: model = temp('models/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_best_model_BVP.txt'),
            info_model = temp('models/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_info_model_BVP.csv'),
            training_loss = temp('models/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_training_loss_BVP.csv'),
            validation_loss = temp('models/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_validation_loss_BVP.csv')
    script: 'scripts/training_ML.py'

# Rule to extract features for ML on all the files Dryad
rule extract_features_files_ML_Dryad:
    input: folder = lambda w: rules.pivot_file_Dryad.output.folder if w.standardization == 'not_standardized' else rules.standardize_pivot_file_Dryad.output.folder,
           attendance = rules.add_number_of_windows_Dryad.output.table
    params: type_of_features = config['type_of_features'], sensor = 'BVP',
            sampling_rate = config['sampling_rate_E4_BVP'], seed = config['seeds'][0]
    output: folder = temp(directory('data/Dryad/{standardization}/features_ML/{window_size_sec}_sec/'))
    script: 'scripts/extract_features_files.py'

# Rule to extract predictions for the test set per session Dryad
rule test_per_session_ML_Dryad:
    input: model = rules.training_ML_Dryad.output.model, 
           info_model = rules.training_ML_Dryad.output.info_model, 
           folder = rules.extract_features_files_ML_Dryad.output.folder,
           attendance = rules.add_number_of_windows_Dryad.output.table
    params: sensor = 'BVP', seed = lambda w: config['seeds'][int(w.seed_n)]
    output: preds = temp('models/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv')
    log: log = 'logs/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_BVP.log'
    script: 'scripts/test_per_session_ML_Dryad.py'

# Rule to evaluate test per session, per pairs of users and extract tops and tops percentage for ML Dryad
rule eval_test_per_session_ML_Dryad:
    input: data = rules.test_per_session_ML_Dryad.output.preds
    params: model_name = 'XGBoost', tops = config['tops'], sensor = 'BVP', percentage_data = 1
    output: per_session = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_session.csv'),
            per_pairs = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_per_pairs.csv'),
            tops = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv'),
            tops_per_user = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops_per_user.csv')
    log: log = 'logs/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_aggregate_test_per_session_BVP.log'
    script: 'scripts/test_per_session_evaluation.py'

# Rule to compute evaluation metrics per session Dryad
rule compute_evaluation_metrics_per_session_ML_all_pairs_Dryad:
    input: data = rules.eval_test_per_session_ML_Dryad.output.per_session
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to compute evaluation metrics per window all possible pairs Dryad
rule compute_evaluation_metrics_per_window_ML_Dryad:
    input: data = rules.test_per_session_ML_Dryad.output.preds
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per window all possible pairs Dryad
rule concat_evaluation_metrics_per_window_ML_all_pairs_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_window_BVP_all_pairs.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_window.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per window all possible pairs Dryad
rule evaluation_metrics_per_window_ML_all_pairs_Dryad:
    input: data = rules.concat_evaluation_metrics_per_window_ML_all_pairs_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.csv', latex = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_window.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to concat evaluation metrics per session Dryad
rule concat_evaluation_metrics_per_session_ML_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_session_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_session.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to create table evaluation metrics per session Dryad
rule evaluation_metrics_per_session_ML_Dryad:
    input: data = rules.concat_evaluation_metrics_per_session_ML_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.csv', latex = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_session.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute evaluation metrics per users pairs Dryad
rule compute_evaluation_metrics_per_pairs_ML_Dryad:
    input: data = rules.eval_test_per_session_ML_Dryad.output.per_pairs
    params: model_name = 'XGBoost', dict_scoring = config['dict_scoring'], percentage_data = 1
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv')
    script: 'scripts/compute_evaluation_metrics.py'

# Rule to concat evaluation metrics per users pairs Dryad
rule concat_evaluation_metrics_per_pairs_ML_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_metrics_per_pairs_BVP.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_per_pairs.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to concat tops Dryad
rule concat_evaluation_metrics_tops_ML_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP_tops.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_tops.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops Dryad
rule evaluation_metrics_tops_ML_Dryad:
    input: data = rules.concat_evaluation_metrics_tops_ML_Dryad.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops.csv', latex = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to create table evaluation metrics per users pairs Dryad
rule evaluation_metrics_per_pairs_ML_Dryad:
    input: data = rules.concat_evaluation_metrics_per_pairs_ML_Dryad.output.table
    priority: 600
    params: dict_scoring = config['dict_scoring'], aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.csv', latex = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_per_pairs.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule compute static attributes Dryad
rule compute_static_attributes_Dryad:
    input: data = dryad_survey_path
    params: static_attributes = config['static_attributes_Dryad']
    output: table = temp('data/Dryad/static_attributes.csv')
    log: log = 'logs/Dryad/compute_static_attributes.log'
    script: 'scripts/compute_static_attributes_Dryad.py'

# Rule to compute tops per static attributes
rule compute_tops_static_attributes_Dryad:
    input: demographics = rules.compute_static_attributes_Dryad.output.table,
           attendance = rules.add_number_of_windows_Dryad.output.table
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_Dryad'],
            seed = lambda w: config['seeds'][int(w.seed_n)]
    output: tops_per_user = temp('results/Dryad/{standardization}/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes.csv')
    script: 'scripts/static_attributes_assessment_top_Dryad.py'

# Rule to concat tops per static attributes
rule concat_evaluation_metrics_tops_static_attributes_Dryad:
    input: data = expand('results/Dryad/{{standardization}}/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops
rule evaluation_metrics_tops_static_attributes_Dryad:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_Dryad.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.csv', latex = 'results/Dryad/{standardization}/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops per static attributes CNN
rule compute_tops_static_attributes_Dryad_CNN:
    input: demographics = rules.compute_static_attributes_Dryad.output.table,
           predictions = rules.test_per_session_CNN_Dryad.output.preds
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_Dryad']
    output: tops_per_user = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_CNN.csv')
    script: 'scripts/static_attributes_assessment_top_w_model.py'

# Rule to concat tops per static attributes CNN
rule concat_evaluation_metrics_tops_static_attributes_Dryad_CNN:
    input: data = expand('results/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_CNN.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes_w_CNN.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops CNN
rule evaluation_metrics_tops_static_attributes_Dryad_CNN:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_Dryad_CNN.output.table
    priority: 800
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.csv', latex = 'results/Dryad/{standardization}/CNN/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_CNN.tex'
    script: 'scripts/create_table_evaluation.py'

# Rule to compute tops per static attributes ML
rule compute_tops_static_attributes_Dryad_ML:
    input: demographics = rules.compute_static_attributes_Dryad.output.table,
           predictions = rules.test_per_session_ML_Dryad.output.preds
    params: percentage_data = 1, tops = config['tops'], sensor = 'BVP', attributes = config['static_attributes_Dryad']
    output: tops_per_user = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_ML.csv')
    script: 'scripts/static_attributes_assessment_top_w_model.py'

# Rule to concat tops per static attributes ML
rule concat_evaluation_metrics_tops_static_attributes_Dryad_ML:
    input: data = expand('results/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_preds_BVP_tops_per_user_static_attributes_w_ML.csv', seed_n = seed_ns, fold_n = folds)
    output: table = temp('results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_aggregated_metrics_tops_static_attributes_w_ML.csv')
    run: pd.concat([pd.read_csv(x) for x in input]).to_csv(output[0], index=False)

# Rule to compute evaluation metrics per tops ML
rule evaluation_metrics_tops_static_attributes_Dryad_ML:
    input: data = rules.concat_evaluation_metrics_tops_static_attributes_Dryad_ML.output.table
    priority: 600
    params: dict_scoring = str({f'Top_{i}': [] for i in config['tops']}), aggregated_by = "['Model', 'Window_size_sec', 'Standardization']"
    output: table = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.csv', latex = 'results/Dryad/{standardization}/ML/{window_size_sec}_sec/BVP_evaluation_metrics_tops_static_attributes_w_ML.tex'
    script: 'scripts/create_table_evaluation.py'

# Participant-level Top-k accuracy with bootstrap CIs and paired comparisons.
def participant_level_outputs(prefix):
    return dict(per_run = prefix + 'BVP_tops_per_participant_per_run.csv',
                per_participant = prefix + 'BVP_tops_per_participant.csv',
                summary = prefix + 'BVP_tops_participant_bootstrap.csv',
                summary_latex = prefix + 'BVP_tops_participant_bootstrap.tex',
                paired = prefix + 'BVP_tops_participant_paired.csv',
                paired_latex = prefix + 'BVP_tops_participant_paired.tex')

rule participant_level_tops_LAUREATE:
    input: snn = expand('models/LAUREATE/1/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv', seed_n = seed_ns, fold_n = folds),
           xgb = expand('models/LAUREATE/1/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv', seed_n = seed_ns, fold_n = folds),
           demographics = laureate_path + '/demographics.csv'
    params: tops = config['tops'], attributes = config['static_attributes_LAUREATE'], n_boot = 10000, seed = config['seeds'][0]
    output: **participant_level_outputs('results/LAUREATE/1/{standardization}/{window_size_sec}_sec/')
    script: 'scripts/participant_level_analysis.py'

rule participant_level_tops_Dryad:
    input: snn = expand('models/Dryad/{{standardization}}/CNN/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv', seed_n = seed_ns, fold_n = folds),
           xgb = expand('models/Dryad/{{standardization}}/ML/{{window_size_sec}}_sec/seed_{seed_n}_fold_{fold_n}_test_per_session_preds_BVP.csv', seed_n = seed_ns, fold_n = folds),
           demographics = rules.compute_static_attributes_Dryad.output.table
    params: tops = config['tops'], attributes = config['static_attributes_Dryad'], n_boot = 10000, seed = config['seeds'][0]
    output: **participant_level_outputs('results/Dryad/{standardization}/{window_size_sec}_sec/')
    script: 'scripts/participant_level_analysis.py'
