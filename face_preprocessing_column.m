% Script para Atividade 8: Controle de Acesso

clear; clc; close all;

pkg load image;
pkg load statistics;

% --- Carrega imagens dos 15 individuos AUTORIZADOS ---
part1 = 'subject0';
part2 = 'subject';
part3 = {'.centerlight' '.glasses' '.happy' '.leftlight' '.noglasses' '.normal' '.rightlight' '.sad' '.sleepy' '.surprised' '.wink'};
part4 = strvcat(part3);
Nind = 15;
Nexp = length(part3);
X = []; Y = [];

disp('Carregando individuos autorizados...');
for i = 1:Nind
    for j = 1:Nexp
        if i < 10
            nome = strcat(part1, int2str(i), part4(j,:));
        else
            nome = strcat(part2, int2str(i), part4(j,:));
        end
        Img = imread(nome);
        Ar = imresize(Img, [20 20]);
        A = im2double(Ar);
        a = A(:);
        ROT = i; % Rotulo de 1 a 15
        X = [X a];
        Y = [Y ROT];
    end
end

% --- Carrega as 11 imagens do INTRUSO ---
disp('Carregando individuo intruso...');
Nintruso = 11;
for k = 1:Nintruso
    nome_intruso = strcat('intruder.', int2str(k), '.gif');
    try
        Img = imread(nome_intruso);
        Ar = imresize(Img, [20 20]);
        A = im2double(Ar);
        a = A(:);
        ROT = Nind + 1; % Rotulo do intruso sera 16
        X = [X a];
        Y = [Y ROT];
    catch
        warning('Nao foi possivel encontrar a imagem: %s', nome_intruso);
    end
end

disp('Pré-processamento da base de acesso...');
% --- Aplica a sequencia de pré-processamento da Atividade 7 ---
% 1. PCA com q=85
[V, L, VEi] = pcacov(cov(X'));
q = 85; % Usando o valor que encontramos
Vq = V(:,1:q); Qq = Vq';
X_pca = Qq*X;

% 2. Transformacao de Box-Cox
X_pca = X_pca';
X_boxcox = boxcox(X_pca);

% 3. Normalizacao Z-score
X_final = zscore(X_boxcox);

% Monta a matriz final
Z = [X_final Y(1,:)'];

% Salva o arquivo final
save temp_data.dat Z;
movefile('temp_data.dat', 'recfaces.dat');

disp('Pré-processamento da Atividade 8 concluído com sucesso!');
