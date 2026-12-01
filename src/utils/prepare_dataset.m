function [manifest, splits, auditSummary, speakerSummary] = prepare_dataset(cfg)
% PREPARE_DATASET Run Milestone 2 audit, speaker inference, and split export.
%
% Syntax:
%   [manifest, splits, auditSummary, speakerSummary] = prepare_dataset()
%   [manifest, splits, auditSummary, speakerSummary] = prepare_dataset(cfg)
%
% Input:
%   cfg - Project configuration struct returned by project_config().
%         If omitted or empty, project_config() is called automatically.
%
% Outputs:
%   manifest       - Full 3,682-row utterance table with speaker_id and split.
%   splits         - Struct with train/val/test tables, disjoint speaker lists,
%                    and split summary metrics.
%   auditSummary   - Dataset audit summary struct from audit_dataset().
%   speakerSummary - Per-speaker summary table from infer_speaker_groups().
%
% Side Effects:
%   Writes the following files to cfg.paths.processed_data:
%     - dataset_manifest.csv, dataset_manifest.mat
%     - train_split.csv, val_split.csv, test_split.csv
%     - splits.mat

if nargin < 1 || isempty(cfg)
    cfg = project_config();
end

set_seed(cfg.seed);
outDir = ensure_dir(cfg.paths.processed_data);

[manifest, auditSummary]   = audit_dataset(cfg);
[manifest, speakerSummary] = infer_speaker_groups(manifest);
[manifest, splits]         = create_speaker_disjoint_splits(manifest, cfg);

% Save full manifest (.csv and .mat)
manifestCsvPath = fullfile(outDir, 'dataset_manifest.csv');
manifestMatPath = fullfile(outDir, 'dataset_manifest.mat');
writetable(manifest, manifestCsvPath);
save(manifestMatPath, 'manifest', 'auditSummary', 'speakerSummary');

% Save split CSVs
writetable(splits.train, fullfile(outDir, 'train_split.csv'));
writetable(splits.val,   fullfile(outDir, 'val_split.csv'));
writetable(splits.test,  fullfile(outDir, 'test_split.csv'));

% Save canonical splits.mat bundle
trainTable    = splits.train;
valTable      = splits.val;
testTable     = splits.test;
trainSpeakers = splits.trainSpeakers;
valSpeakers   = splits.valSpeakers;
testSpeakers  = splits.testSpeakers;
splitSummary  = splits.summary;

save(fullfile(outDir, 'splits.mat'), ...
    'trainTable', 'valTable', 'testTable', ...
    'trainSpeakers', 'valSpeakers', 'testSpeakers', ...
    'splitSummary', 'splits');

end
