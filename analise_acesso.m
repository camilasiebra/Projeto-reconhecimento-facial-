% Script para Atividade 8: Analise de Desempenho do Controle de Acesso

clear; clc; close all;

% Carrega os dados processados (com autorizados e intruso)
load('recfaces.dat');

% --- Escolha o classificador para testar ---
% Para testar outros, comente a linha atual e descomente a desejada.
% O MQ foi o melhor no ultimo teste, entao vamos usa-lo.
classifier_func = @linearMQ;
% classifier_func = @perceptron_logistico;
% classifier_func = @mlp_1h;
% classifier_func = @mlp_2h;

% Parametros
Nr = 50;
Ptrain = 80;
AUTORIZADO = 1;
INTRUSO = 2;
Nind_autorizados = 15;

% Converte os rotulos para um problema binario
% Rotulos de 1 a 15 -> Classe 1 (AUTORIZADO)
% Rotulo 16 -> Classe 2 (INTRUSO)
D = Z;
Y_original = D(:,end);
Y_binario = (Y_original > Nind_autorizados) + 1; % +1 para ter classes 1 e 2
D(:,end) = Y_binario;

% Variaveis para armazenar as metricas de cada rodada
metrics = zeros(Nr, 5); % Colunas: Acuracia, Taxa FN, Taxa FP, Sensibilidade, Precisao

disp(['Iniciando analise de acesso com ' func2str(classifier_func) '...']);

% Roda o experimento 50 vezes
for r = 1:Nr
    [~, TX_OK, W, Y_pred, Y_true] = classifier_func(D, 1, Ptrain);

    % Calcula a matriz de confusao
    TP = sum(Y_pred == INTRUSO & Y_true == INTRUSO);       % Intruso detectado
    TN = sum(Y_pred == AUTORIZADO & Y_true == AUTORIZADO); % Autorizado liberado
    FP = sum(Y_pred == INTRUSO & Y_true == AUTORIZADO);    % Autorizado barrado (Falso Positivo)
    FN = sum(Y_pred == AUTORIZADO & Y_true == INTRUSO);    % Intruso liberado (Falso Negativo)

    % Calcula as metricas para esta rodada
    accuracy = (TP + TN) / (TP + TN + FP + FN);
    fn_rate = FN / (FN + TP); % Taxa de Falsos Negativos
    fp_rate = FP / (FP + TN); % Taxa de Falsos Positivos
    sensitivity = TP / (TP + FN); % Sensibilidade (Recall)
    precision = TP / (TP + FP);

    % Lida com divisao por zero (caso nao haja TP ou FP)
    if isnan(precision), precision = 0; end

    metrics(r, :) = [accuracy, fn_rate, fp_rate, sensitivity, precision];
end

% Calcula a media e o desvio padrao para cada metrica
mean_metrics = mean(metrics, 1) * 100;
std_metrics = std(metrics, 1) * 100;

% Exibe os resultados finais
fprintf('\n--- RESULTADOS FINAIS DE CONTROLE DE ACESSO ---\n');
fprintf('Métricas (média +/- desvio padrão) em 50 rodadas:\n');
fprintf(' -> Acurácia:         %.2f%% (+/- %.2f%%)\n', mean_metrics(1), std_metrics(1));
fprintf(' -> Taxa Falso Negativo (Intruso liberado): %.2f%% (+/- %.2f%%)\n', mean_metrics(2), std_metrics(2));
fprintf(' -> Taxa Falso Positivo (Autorizado barrado): %.2f%% (+/- %.2f%%)\n', mean_metrics(3), std_metrics(3));
fprintf(' -> Sensibilidade (Recall): %.2f%% (+/- %.2f%%)\n', mean_metrics(4), std_metrics(4));
fprintf(' -> Precisão:         %.2f%% (+/- %.2f%%)\n', mean_metrics(5), std_metrics(5));
