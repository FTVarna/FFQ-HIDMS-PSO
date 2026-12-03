function fmin = FFQ_HIDMSPSO(fhd, fId, n, d, range, Tmax)
%FFQ_HIDMSPSO Minimise a bounded objective with fission-fusion quorum PSO.
%   fmin = FFQ_HIDMSPSO(fhd,fId,n,d,[LB UB],Tmax) returns the best cost.
%   fhd receives d-by-n positions and fId, and returns one cost per column.
%
%   F. T. Varna and P. Husbands, "HIDMS-PSO with Bio-inspired Fission-Fusion
%   Behaviour and a Quorum Decision Mechanism," IEEE CEC, 2021, pp. 1398-1405.
%   https://doi.org/10.1109/CEC45853.2021.9504755

if ~isscalar(n) || ~isfinite(n) || n <= 0 || rem(n, 4) ~= 0
    error('FFQ_HIDMSPSO:PopulationSize', 'Use a positive swarm size divisible by four.');
end
rand('seed', sum(100 * clock));  %#ok<RAND,CLOCK> Preserve the original generator.

lower = range(1);
upper = range(2);
maxSpeed = 0.15 * (upper - lower);
steps = 1:Tmax;
baseWeight = 0.99 + (0.2 - 0.99) * (1 ./ (1 + exp(-5 * (2 * steps / Tmax - 1))));
higherWeight = min(baseWeight + 0.15, 0.99);
lowerWeight = max(baseWeight - 0.15, 0.20);
change = steps * 2 / Tmax;
c1 = 2.5 - change;
c2 = 0.5 + change;
reunionPeriod = 100;
checkPeriod = reunionPeriod / 10;
minGap = Tmax * 0.01;
maxGap = Tmax * 0.10;
gap = maxGap;

units = reshape(randperm(n), n/4, 4);  % Columns are master, slave 1, 2, 3.
pairs = zeros(0, 2);                   % Two rows per fission.
fused = zeros(0, 4);                   % Two four-member rows per fusion.
V = zeros(n, d);
X = unifrnd(lower, upper, [n, d]);
PX = X;
F = reshape(feval(fhd, X', fId), 1, n);
PF = F;
[fmin, GX] = updateBest(Inf, [], PF, PX);

for t = steps
    % A gap rounded to zero disables this reshuffle, as in the listing.
    reshuffle = gap > 0 && mod(t, gap) == 0;
    check = mod(t, checkPeriod) == 0;
    if reshuffle
        units = shuffleColumns(units);
        pairs = shuffleColumns(pairs);
        fused = shuffleColumns(fused);
    end
    if check
        [units, pairs, fused] = restructure(units, pairs, fused, X, F);
    end
    if mod(t, reunionPeriod) == 0
        units = reshape(randperm(n), n/4, 4);
        pairs = zeros(0, 2);
        fused = zeros(0, 4);
    end

    useUnits = t <= 0.9 * Tmax;
    if useUnits && (t == 1 || reshuffle || check)
        membership = indexMembers({units, pairs, fused}, n);
    end
    meanCost = mean(F);  % Costs are fixed for this sweep, positions are live.
    for i = 1:n
        if F(i) >= meanCost
            w = higherWeight(t);
        else
            w = lowerWeight(t);
        end
        personal = PX(i, :);
        social = GX;
        drawMasterLast = false;
        if useUnits
            row = membership(i, 2);
            role = membership(i, 3);
            switch membership(i, 1)
                case 1
                    [personal, social, drawMasterLast] = intactGuides(i, row, role, units, X, PX, F);
                case 2
                    social = fissionGuide(pairs, X, PX);
                case 3
                    order = randperm(size(fused, 1));
                    peer = order(find(order ~= row, 1));
                    id = fused(peer, role);
                    if randi([0 1]) == 0
                        social = X(id, :);
                    else
                        social = PX(id, :);
                    end
            end
        end

        r1 = rand(1, d);
        r2 = rand(1, d);
        if drawMasterLast
            % These two outward master strategies draw their guide after r2.
            social = PX(units(randi(size(units, 1)), 1), :);
        end
        velocity = w * V(i, :) + c1(t) * r1 .* (personal - X(i, :)) ...
                               + c2(t) * r2 .* (social - X(i, :));
        V(i, :) = min(max(velocity, -maxSpeed), maxSpeed);
        X(i, :) = min(max(X(i, :) + V(i, :), lower), upper);
    end

    F = reshape(feval(fhd, X', fId), 1, n);
    improved = F < PF;
    PF(improved) = F(improved);
    PX(improved, :) = X(improved, :);
    [fmin, GX] = updateBest(fmin, GX, PF, PX);
    gap = round(maxGap - (maxGap - minGap) * t / Tmax);
end
end

function pool = shuffleColumns(pool)
% Shuffle within each role. A one-row pool keeps each member in its slot.
if ~isempty(pool)
    [rows, cols] = size(pool);
    [~, order] = sort(rand(rows, cols), 1);
    pool = reshape(pool(order + rows * (0:cols-1)), rows, cols);
end
end

function membership = indexMembers(pools, n)
% Particle ID indexes a row containing its pool, unit row and role column.
membership = zeros(n, 3);
for k = 1:numel(pools)
    ids = pools{k};
    [rows, cols] = size(ids);
    if rows > 0
        membership(ids(:), 1) = k;
        membership(ids(:), 2) = repmat((1:rows)', cols, 1);
        membership(ids(:), 3) = repelem((1:cols)', rows);
    end
end
end

function [personal, social, drawMasterLast] = intactGuides(i, row, role, units, X, PX, F)
members = units(row, :);
personal = PX(i, :);
social = [];
drawMasterLast = false;
inward = randi([0 1]) == 0;
if role ~= 1
    if inward || size(units, 1) == 1
        % With one intact unit, the master's pbest supplies the inward guide.
        social = PX(members(1), :);
    else
        peers = units(:, role);
        peers(row) = [];
        order = randperm(numel(peers));
        social = X(peers(order(1)), :);
    end
    return
end

behaviour = randi(3);
if inward
    slaves = members(2:4);
    switch behaviour
        case 1
            [~, slot] = max(rowRMSE(X(i, :), X(slaves, :)));
            social = PX(slaves(slot), :);
        case 2
            [~, slot] = min(F(slaves));
            social = PX(slaves(slot), :);
        case 3
            social = mean([X(slaves(1), :); PX(slaves(2), :); X(slaves(3), :)], 1);
    end
elseif behaviour == 1
    social = unitMean(units(randi(size(units, 1)), :), X, PX);
else
    if behaviour == 3
        personal = unitMean(members, X, PX);
    end
    drawMasterLast = true;
end
end

function centre = unitMean(ids, X, PX)
% The master and second slave contribute personal-best positions.
centre = mean([PX(ids(1), :); X(ids(2), :); PX(ids(3), :); X(ids(4), :)], 1);
end

function social = fissionGuide(pairs, X, PX)
behaviour = randi(4);
useCurrent = randi([0 1]) == 0;
switch behaviour
    case 1
        [~, row] = max(rowRMSE(X(pairs(:, 1), :), X(pairs(:, 2), :)));
    case 2
        row = randi(size(pairs, 1));
    case 3
        row = 1;
    case 4
        row = size(pairs, 1);
end
id = pairs(row, randi(2));
if useCurrent
    social = X(id, :);
else
    social = PX(id, :);
end
end

function distances = rowRMSE(first, second)
% Root mean squared coordinate difference for each pair of positions.
distances = sqrt(mean((first - second).^2, 2));
end

function [units, pairs, fused] = restructure(units, pairs, fused, X, F)
% Each proposal starts from the same pre-movement diversity snapshot.
nUnits = size(units, 1);
if nUnits < 2 || size(pairs, 1) >= 6 || size(fused, 1) >= 4
    return
end
masters = X(units(:, 1), :);
memberMSE = zeros(nUnits, 4, 'like', X);  % Master-to-self distance is zero.
for role = 2:4
    memberMSE(:, role) = mean((masters - X(units(:, role), :)).^2, 2);
end
diversity = sum(memberMSE, 2);
candidates = find(diversity < mean(diversity));
approved = false;
for k = 1:numel(candidates)
    row = candidates(k);
    ids = units(row, :);
    split = randi([0 1]) == 1;
    if split
        otherPool = fused;
    else
        otherPool = pairs;
    end
    approved = quorumApproves(F(ids), memberMSE(row, :), otherPool);
    if approved
        break  % At most one approved change in this check.
    end
end
if ~approved
    return
end
if split
    order = randperm(4);
    pairs = [pairs; ids(order(1:2)); ids(order(3:4))];
    units(row, :) = [];
else
    order = randperm(nUnits);
    peer = order(find(order ~= row, 1));
    fused = [fused; ids; units(peer, :)];
    units([row peer], :) = [];
end
end

function approved = quorumApproves(costs, memberMSE, otherPool)
% Keep the listing's role sampling: one role draw per opposite-pool row,
% normalised by its particle count. With no such rows every fraction is 1.
if isempty(otherPool)
    fraction = ones(1, 4);
else
    draws = randi([1 4], [1 size(otherPool, 1)]);
    fraction = sum(draws(:) == (1:4), 1) / numel(otherPool);
end
[~, order] = sort(costs, 'ascend');
fitnessRank = zeros(1, 4);
fitnessRank(order) = 4:-1:1;
response = memberMSE ./ (1 + fraction.^(fitnessRank / 10));
threshold = mean(response);
above = nnz(response > threshold);
below = nnz(response < threshold);
if above == below
    above = nnz(response > response(1));  % Recount against the master's response.
end
approved = above > 2;
end

function [best, position] = updateBest(best, position, PF, PX)
[cost, id] = min(PF);
if cost < best
    best = cost;
    position = PX(id, :);
end
end
