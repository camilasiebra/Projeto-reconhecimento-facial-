function [Xt, lambda] = boxcox(X)
%--------------------------------------------------------------------------
% Implementacao da transformacao de Box-Cox para Octave.
% Encontra o valor otimo de lambda e aplica a transformacao.
%--------------------------------------------------------------------------
    if nargin < 1
        error('boxcox: Not enough input arguments.');
    end

    % Define uma faixa de valores para lambda a serem testados
    lambdas = -5:0.01:5;
    [N, p] = size(X);
    loglikelihoods = zeros(size(lambdas));
    minX = min(X(:));

    % Garante que todos os dados sao positivos, adicionando um offset se necessario
    if minX <= 0
        X = X - minX + 1e-6;
    end

    for j = 1:p
        x_col = X(:, j);
        ll = zeros(size(lambdas));
        for i = 1:length(lambdas)
            lambda_val = lambdas(i);
            if abs(lambda_val) < 1e-9
                y = log(x_col);
            else
                y = (x_col.^lambda_val - 1) / lambda_val;
            end
            % Log-likelihood para encontrar o melhor lambda
            ll(i) = -N/2 * log(var(y, 1)) + (lambda_val - 1) * sum(log(x_col));
        end
        loglikelihoods = loglikelihoods + ll;
    end

    [~, max_idx] = max(loglikelihoods);
    lambda = lambdas(max_idx);

    % Aplica a transformacao com o lambda otimo
    if abs(lambda) < 1e-9
        Xt = log(X);
    else
        Xt = (X.^lambda - 1) / lambda;
    end
end
