function [STATS, TX_OK, W, Y_pred, Y_true] = perceptron_logistico(D, Nr, Ptrain)
%--------------------------------------------------------------------------
% [STATS, TX_OK, W] = perceptron_logistico(D, Nr, Ptrain)
%
% Funcao para o treinamento e teste do Perceptron Logistico (PL) usando
% a estrategia um-contra-todos para múltiplas classes.
%--------------------------------------------------------------------------

% Parametros do algoritmo
ETA = 0.01;      % Taxa de aprendizado
MAX_EPOCH = 200; % Numero maximo de epocas de treinamento

% Separa os dados (X) dos rotulos (Y)
X = D(:,1:end-1);
Y = D(:,end);

Nc = max(Y);
[N, p] = size(X);
TX_OK = zeros(Nr,1);

% Loop para as Nr repeticoes
for r = 1:Nr
    %fprintf('Rodada PL: %d de %d\n', r, Nr);

    % Separa aleatoriamente os dados em treino e teste
    indices = randperm(N);
    Ntrain = round(Ptrain/100 * N);
    idx_train = indices(1:Ntrain);
    idx_test = indices(Ntrain+1:end);

    X_train = X(idx_train, :);
    Y_train_labels = Y(idx_train);
    X_test = X(idx_test, :);
    Y_test_labels = Y(idx_test);

    % Adiciona o bias
    X_train = [ones(size(X_train,1), 1) X_train];
    X_test = [ones(size(X_test,1), 1) X_test];

    % --- FASE DE TREINAMENTO (UM-CONTRA-TODOS) ---
    % Vamos treinar um classificador binario para cada classe
    W = zeros(p + 1, Nc); % Matriz de pesos (uma coluna por classe)

    for i = 1:Nc
        % Cria rotulos binarios para a classe 'i' vs. todas as outras
        Y_train_binary = (Y_train_labels == i);

        % Inicia os pesos para este classificador
        w_class_i = randn(p + 1, 1) * 0.1;

        % Loop de treinamento (epocas)
        for epoch = 1:MAX_EPOCH
            % Saida do modelo (usando funcao sigmoide)
            saida = 1 ./ (1 + exp(-X_train * w_class_i));

            % Calcula o erro
            erro = Y_train_binary - saida;

            % Atualiza os pesos (gradiente descendente)
            w_class_i = w_class_i + ETA * (X_train' * erro);
        end
        W(:, i) = w_class_i; % Armazena os pesos treinados para a classe 'i'
    end

    % --- FASE DE TESTE ---
    % Calcula os scores para cada classe (um-contra-todos)
    scores = X_test * W;

    % A classe prevista eh a que tem o maior score
    [~, Y_pred_labels] = max(scores, [], 2);

    % Calcula a taxa de acerto
    acertos = sum(Y_pred_labels == Y_test_labels);
    taxa_acerto = acertos / length(Y_test_labels);
    TX_OK(r) = taxa_acerto;
end

% Calcula as estatisticas finais
STATS(1) = mean(TX_OK) * 100;
STATS(2) = min(TX_OK) * 100;
STATS(3) = max(TX_OK) * 100;
STATS(4) = median(TX_OK) * 100;
STATS(5) = std(TX_OK) * 100;

% Retorna a lista de predicoes e os rotulos verdadeiros
Y_pred = Y_pred_labels;
Y_true = Y_test_labels;
end
