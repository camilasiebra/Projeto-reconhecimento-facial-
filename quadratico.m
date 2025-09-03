function [STATS, TX_OK, X, m, S, posto] = quadratico(D, Nr, Ptrain)
%--------------------------------------------------------------------------
% Funcao para o classificador Quadratico Gaussiano.
% Assume que cada classe tem sua propria matriz de covariancia.
%
% D      -> Matriz de dados. As colunas sao os atributos e a ultima coluna
%           eh o rotulo da classe.
% Nr     -> Numero de repeticoes (rodadas) de treino/teste.
% Ptrain -> Porcentagem de dados a serem usados para treinamento.
%
% STATS  -> Estatisticas de desempenho (media, min, max, mediana, desvio).
% TX_OK  -> Vetor com as taxas de acerto de cada uma das Nr rodadas.
% ... (outras saidas sao especificas deste classificador)
%--------------------------------------------------------------------------

% Separa os dados (X) dos rotulos (Y)
X = D(:,1:end-1);
Y = D(:,end);

Nc = max(Y); % Numero de classes
[N, p] = size(X); % Dimensoes dos dados
TX_OK = zeros(Nr,1); % Vetor para taxas de acerto

% Loop para as Nr repeticoes
for r = 1:Nr
    %fprintf('Rodada Quadratico: %d de %d\n', r, Nr);

    % Separa aleatoriamente os dados em treino e teste
    indices = randperm(N);
    Ntrain = round(Ptrain/100 * N);
    idx_train = indices(1:Ntrain);
    idx_test = indices(Ntrain+1:end);

    X_train = X(idx_train, :);
    Y_train = Y(idx_train);
    X_test = X(idx_test, :);
    Y_test = Y(idx_test);

    % --- FASE DE TREINAMENTO ---
    % Calcula a media e a matriz de covariancia para CADA classe
    m = zeros(Nc, p); % Matriz para guardar as medias de cada classe
    S = cell(Nc, 1);  % Estrutura para guardar as covariancias de cada classe
    P = zeros(Nc, 1);  % Vetor para as probabilidades a priori

    for i = 1:Nc
        % Encontra os dados de treino que pertencem a classe 'i'
        indices_classe_i = find(Y_train == i);
        dados_classe_i = X_train(indices_classe_i, :);

        m(i, :) = mean(dados_classe_i); % Media da classe i
        S{i} = cov(dados_classe_i);     % Covariancia da classe i
        P(i) = length(indices_classe_i) / Ntrain; % Probabilidade a priori
    end

    % --- FASE DE TESTE ---
    Ntest = size(X_test, 1);
    scores = zeros(Ntest, Nc); % Matriz para guardar os scores de cada amostra

    for i = 1:Nc
        % Para cada classe, calcula o score para todas as amostras de teste
        Xm = X_test - m(i, :); % Subtrai a media

        % Discriminante quadratico
        % Usamos pseudo-inversa (pinv) para evitar problemas com matrizes singulares
        log_det_S = log(det(S{i} + eye(p)*1e-6)); % Adiciona pequena regularizacao
        term1 = -0.5 * log_det_S;
        term2 = -0.5 * sum((Xm * pinv(S{i})) .* Xm, 2);
        term3 = log(P(i));
        scores(:, i) = term1 + term2 + term3;
    end

    % A classe prevista eh a que tem o maior score
    [~, Y_pred] = max(scores, [], 2);

    % Calcula a taxa de acerto
    taxa_acerto = sum(Y_pred == Y_test) / Ntest;
    TX_OK(r) = taxa_acerto;

    % Guarda o posto da matriz de covariancia (nao essencial para a logica)
    posto = 0; % Simplificado
end

% Calcula as estatisticas finais
STATS(1) = mean(TX_OK) * 100;
STATS(2) = min(TX_OK) * 100;
STATS(3) = max(TX_OK) * 100;
STATS(4) = median(TX_OK) * 100;
STATS(5) = std(TX_OK) * 100;

end
