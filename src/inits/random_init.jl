function random_init(popSize, m, minDists)
    n, _ = size(minDists)
    [randperm(n)[1:m] for _ = 1:popSize]
end