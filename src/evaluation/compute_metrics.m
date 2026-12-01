function metrics = compute_metrics(y_true, y_pred, classes, class_labels)
% COMPUTE_METRICS Compute classification accuracy, confusion matrix, and per-class F1.
%
% Syntax:
%   metrics = compute_metrics(y_true, y_pred)
%   metrics = compute_metrics(y_true, y_pred, classes, class_labels)
%
% Inputs:
%   y_true       - Ground-truth class labels, numeric vector [N, 1].
%   y_pred       - Predicted class labels, numeric vector [N, 1].
%   classes      - Ordered vector of class IDs (default 0:9).
%   class_labels - Cell/string array of display labels matching classes
%                  (default string(classes)).
%
% Outputs:
%   metrics      - Struct containing:
%       .classes            : [1, C] double
%       .class_labels       : [1, C] string
%       .num_samples        : double scalar N
%       .num_correct        : double scalar
%       .accuracy           : double scalar in [0, 1]
%       .accuracy_pct       : double scalar in [0, 100]
%       .confusion_matrix   : [C, C] double (rows = true, cols = predicted)
%       .confusion_row_norm : [C, C] double (row-normalized proportions)
%       .support            : [C, 1] double (ground-truth counts per class)
%       .predicted_counts   : [C, 1] double (predicted counts per class)
%       .precision          : [C, 1] double
%       .recall             : [C, 1] double
%       .f1                 : [C, 1] double
%       .macro_precision    : double scalar
%       .macro_recall       : double scalar
%       .macro_f1           : double scalar
%       .weighted_f1        : double scalar
%       .min_f1             : double scalar
%       .min_recall         : double scalar
%       .per_class_table    : MATLAB table summarizing per-digit metrics
%       .no_collapsed_classes : logical scalar (all classes predicted & recall > 0)

if nargin < 3 || isempty(classes)
    classes = 0:9;
end
classes = double(classes(:)');
num_classes = numel(classes);

if nargin < 4 || isempty(class_labels)
    class_labels = string(classes);
else
    class_labels = string(class_labels(:)');
end
if numel(class_labels) ~= num_classes
    error('ASR:LabelCountMismatch', 'class_labels length (%d) must match classes (%d).', ...
        numel(class_labels), num_classes);
end

y_true = double(y_true(:));
y_pred = double(y_pred(:));
if numel(y_true) ~= numel(y_pred) || isempty(y_true)
    error('ASR:InvalidPredictions', 'y_true and y_pred must be non-empty vectors of equal length.');
end
if any(~isfinite(y_true)) || any(~isfinite(y_pred))
    error('ASR:NonFiniteLabels', 'y_true and y_pred must contain only finite values.');
end

[~, true_idx] = ismember(y_true, classes);
[~, pred_idx] = ismember(y_pred, classes);
if any(true_idx == 0) || any(pred_idx == 0)
    error('ASR:UnknownClassLabel', 'Labels in y_true or y_pred fall outside classes.');
end

n = numel(y_true);
cm = accumarray([true_idx, pred_idx], 1, [num_classes, num_classes]);
support = sum(cm, 2);
pred_counts = sum(cm, 1)';
tp = diag(cm);

row_denom = max(support, 1);
cm_row_norm = cm ./ row_denom;

precision = zeros(num_classes, 1);
recall = zeros(num_classes, 1);
f1 = zeros(num_classes, 1);

for c = 1:num_classes
    if pred_counts(c) > 0
        precision(c) = tp(c) / pred_counts(c);
    end
    if support(c) > 0
        recall(c) = tp(c) / support(c);
    end
    if (precision(c) + recall(c)) > 0
        f1(c) = 2 * precision(c) * recall(c) / (precision(c) + recall(c));
    end
end

num_correct = sum(tp);
accuracy = num_correct / n;

per_class_table = table( ...
    classes(:), class_labels(:), support, pred_counts, tp, precision, recall, f1, ...
    'VariableNames', {'Digit', 'Label', 'Support', 'Predicted', 'Correct', 'Precision', 'Recall', 'F1'});

metrics = struct();
metrics.classes              = classes;
metrics.class_labels         = class_labels;
metrics.num_samples          = double(n);
metrics.num_correct          = double(num_correct);
metrics.accuracy             = double(accuracy);
metrics.accuracy_pct         = double(100 * accuracy);
metrics.confusion_matrix     = double(cm);
metrics.confusion_row_norm   = double(cm_row_norm);
metrics.support              = double(support);
metrics.predicted_counts     = double(pred_counts);
metrics.precision            = double(precision);
metrics.recall               = double(recall);
metrics.f1                   = double(f1);
metrics.macro_precision      = double(mean(precision));
metrics.macro_recall         = double(mean(recall));
metrics.macro_f1             = double(mean(f1));
metrics.weighted_f1          = double(sum(f1 .* support) / max(sum(support), 1));
metrics.min_f1               = double(min(f1));
metrics.min_recall           = double(min(recall));
metrics.per_class_table      = per_class_table;
metrics.no_collapsed_classes = all(pred_counts > 0) && all(recall > 0);

end
