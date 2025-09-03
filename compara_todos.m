clear; clc; close all;

% Carrega os dados pre-processados (agora com dimensionalidade reduzida)
dados_carregados = load('recfaces.dat');
D = dados_carregados.Z;

% Carrega o pacote de estatisticas
pkg load statistics

% Parametros do experimento
Nr=50;      % No. de repeticoes
Ptrain=80;  % Porcentagem de treinamento

disp('Iniciando Classificador MQ...');
tic;
[STATS_MQ, TX_OK_MQ]=linearMQ(D,Nr,Ptrain);
Tempo_MQ=toc;
disp('MQ finalizado.');

disp('Iniciando Perceptron Logistico...');
tic;
[STATS_PL, TX_OK_PL]=perceptron_logistico(D,Nr,Ptrain);
Tempo_PL=toc;
disp('PL finalizado.');

disp('Iniciando MLP-1H...');
tic;
[STATS_MLP1, TX_OK_MLP1]=mlp_1h(D,Nr,Ptrain);
Tempo_MLP1=toc;
disp('MLP-1H finalizado.');

disp('Iniciando MLP-2H...');
tic;
[STATS_MLP2, TX_OK_MLP2]=mlp_2h(D,Nr,Ptrain);
Tempo_MLP2=toc;
disp('MLP-2H finalizado.');


% Exibe os resultados na tela
fprintf('\n--- RESULTADOS FINAIS (COM REDUCAO DE DIMENSIONALIDADE) ---\n');
fprintf('MQ -> Média de Acerto: %.2f%%, Tempo: %.2fs\n', STATS_MQ(1), Tempo_MQ);
fprintf('PL -> Média de Acerto: %.2f%%, Tempo: %.2fs\n', STATS_PL(1), Tempo_PL);
fprintf('MLP-1H -> Média de Acerto: %.2f%%, Tempo: %.2fs\n', STATS_MLP1(1), Tempo_MLP1);
fprintf('MLP-2H -> Média de Acerto: %.2f%%, Tempo: %.2fs\n', STATS_MLP2(1), Tempo_MLP2);


% Gera o grafico Boxplot final
figure;
boxplot([TX_OK_MQ', TX_OK_PL', TX_OK_MLP1', TX_OK_MLP2']);
set(gca(), "xtick", [1 2 3 4], "xticklabel", {"MQ", "PL", "MLP-1H", "MLP-2H"});
title('Comparacao Final de Classificadores (com PCA)');
xlabel('Classificador');
ylabel('Taxa de Acerto (%)');
