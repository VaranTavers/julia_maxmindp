function min_max(start, minDists, k)
    n, _ = size(minDists)
    v = zeros(Int64, k)

    v[1] = start

    i = 2
    while i <= k
        if i % 2 == 0
            new = argmax(minDists[i, :])
            while new ∈ v
                new = rand(1:n)
            end
            v[i] = new
        else
            new = argmin(minDists[i, :])
            while new ∈ v
                new = rand(1:n)
            end
            v[i] = new
        end

        i += 1
    end

    v
end

function alternate_min_max(popSize, m, minDists)

    [min_max(rand(1:m), minDists, m) for _ = 1:popSize]
end