function [STATS, TX_OK, W1, W2, Y_pred, Y_true] = mlp_1h(D, Nr, Ptrain)
%--------------------------------------------------------------------------
% Funcao para a Rede Neural MLP com 1 camada oculta.
% Treinada com o algoritmo backpropagation.
%--------------------------------------------------------------------------

% Parametros da Rede Neural
ETA = 0.01;       % Taxa de aprendizado
MAX_EPOCH = 1000; % Numero maximo de epocas de treinamento
Q = 50;           % Numero de neuronios na camada oculta

% Separa os dados (X) dos rotulos (Y)
X = D(:,1:end-1);
Y = D(:,end);

Nc = max(Y);
[N, p] = size(X);
TX_OK = zeros(Nr,1);

% Funcao de ativacao sigmoide e sua derivada
sigmoid = @(z) 1 ./ (1 + exp(-z));
sigmoid_deriv = @(a) a .* (1 - a);

% Loop para as Nr repeticoes
for r = 1:Nr
    %fprintf('Rodada MLP-1H: %d de %d\n', r, Nr);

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

    % Converte rotulos de treino para o formato one-hot encoding
    Y_train_onehot = zeros(length(Y_train_labels), Nc);
    for i = 1:length(Y_train_labels)
        Y_train_onehot(i, Y_train_labels(i)) = 1;
    end

    % --- FASE DE TREINAMENTO ---
    % Inicia os pesos aleatoriamente
    W1 = randn(p + 1, Q) * 0.1; % Pesos da camada de entrada para a oculta
    W2 = randn(Q + 1, Nc) * 0.1; % Pesos da camada oculta para a de saida

    % Loop de treinamento (epocas)
    for epoch = 1:MAX_EPOCH
        % --- Forward Propagation ---
        % Camada Oculta
        Z1 = X_train * W1;
        A1 = sigmoid(Z1);
        A1_bias = [ones(size(A1,1), 1) A1]; % Adiciona bias para a proxima camada

        % Camada de Saida
        Z2 = A1_bias * W2;
        A2 = sigmoid(Z2);

        % --- Backpropagation ---
        % Erro da camada de saida
        erro_output = Y_train_onehot - A2;
        delta_output = erro_output .* sigmoid_deriv(A2);

        % Erro da camada oculta
        erro_hidden = delta_output * W2(2:end,:)'; % Nao inclui o peso do bias
        delta_hidden = erro_hidden .* sigmoid_deriv(A1);

        % --- Atualizacao dos Pesos ---
        W2 = W2 + ETA * (A1_bias' * delta_output);
        W1 = W1 + ETA * (X_train' * delta_hidden);
    end

    % --- FASE DE TESTE ---
    % Forward propagation com os dados de teste
    A1_test = sigmoid(X_test * W1);
    A1_test_bias = [ones(size(A1_test,1), 1) A1_test];
    A2_test = sigmoid(A1_test_bias * W2);

    [~, Y_pred_labels] = max(A2_test, [], 2);
    taxa_acerto = sum(Y_pred_labels == Y_test_labels) / length(Y_test_labels);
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
