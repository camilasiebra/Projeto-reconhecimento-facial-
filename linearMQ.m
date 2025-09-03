function [STATS, TX_OK, W, Y_pred, Y_true] = linearMQ(D, Nr, Ptrain)
%--------------------------------------------------------------------------
% [STATS, TX_OK, W] = linearMQ(D, Nr, Ptrain)
%
% Funcao para o treinamento e teste do classificador Linear de Minimos
% Quadrados (MQ).
%
% D      -> Matriz de dados. As colunas sao os atributos e a ultima coluna
%           eh o rotulo da classe.
% Nr     -> Numero de repeticoes (rodadas) de treino/teste.
% Ptrain -> Porcentagem de dados a serem usados para treinamento.
%
% STATS  -> Estatisticas de desempenho (media, min, max, mediana, desvio).
% TX_OK  -> Vetor com as taxas de acerto de cada uma das Nr rodadas.
% W      -> Matriz de pesos calculada na ultima rodada.
%--------------------------------------------------------------------------

% Separa os dados (X) dos rotulos (Y)
X = D(:,1:end-1);
Y = D(:,end);

Nc = max(Y); % Numero de classes (individuos)
[N, p] = size(X); % N = Numero de amostras, p = numero de atributos
TX_OK = zeros(Nr,1); % Vetor para armazenar a taxa de acerto de cada rodada

% Loop para as Nr repeticoes
for r = 1:Nr

    %fprintf('Rodada: %d de %d\n', r, Nr); % Descomente para ver o progresso

    % Separa aleatoriamente os dados em treino e teste
    indices = randperm(N);
    Ntrain = round(Ptrain/100 * N); % Numero de amostras de treino

    % Indices de treino e teste
    idx_train = indices(1:Ntrain);
    idx_test = indices(Ntrain+1:end);

    % Conjuntos de treino
    X_train = X(idx_train, :);
    Y_train_labels = Y(idx_train);

    % Conjuntos de teste
    X_test = X(idx_test, :);
    Y_test_labels = Y(idx_test);

    % Adiciona o bias (termo constante) aos dados de treino e teste
    X_train = [ones(size(X_train,1), 1) X_train];
    X_test = [ones(size(X_test,1), 1) X_test];

    % Converte os rotulos de treino para o formato one-hot encoding
    % Ex: Se o rotulo eh 3 e ha 5 classes, vira [0 0 1 0 0]
    Y_train_onehot = zeros(length(Y_train_labels), Nc);
    for i = 1:length(Y_train_labels)
        Y_train_onehot(i, Y_train_labels(i)) = 1;
    end

    % --- O CORACAO DO CLASSIFICADOR MQ ---
    % Calcula a matriz de pesos W usando a pseudo-inversa
    W = pinv(X_train) * Y_train_onehot;
    % ------------------------------------

    % --- FASE DE TESTE ---
    % Calcula os "scores" para cada classe
    scores = X_test * W;

    % A classe prevista eh a que tem o maior score
    [~, Y_pred_labels] = max(scores, [], 2);

    % Calcula a taxa de acerto
    acertos = sum(Y_pred_labels == Y_test_labels);
    taxa_acerto = acertos / length(Y_test_labels);
    TX_OK(r) = taxa_acerto;

end

% Calcula as estatisticas finais
STATS(1) = mean(TX_OK) * 100;  % Media
STATS(2) = min(TX_OK) * 100;   % Minimo
STATS(3) = max(TX_OK) * 100;   % Maximo
STATS(4) = median(TX_OK) * 100;% Mediana
STATS(5) = std(TX_OK) * 100;   % Desvio Padrao

% --- LINHAS CORRIGIDAS ---
% Retorna a lista de predicoes e os rotulos verdadeiros
Y_pred = Y_pred_labels;
Y_true = Y_test_labels;
end
