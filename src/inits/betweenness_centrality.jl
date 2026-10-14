function bc_single(centralities, m)
    res = zeros(Int64, m)
    for i in 1:m
        new = sample(centralities)
        while new ∈ res
            new = sample(centralities)
        end

        res[i] = new
    end

    res
end

function graph_from_mat(newDists)
    n, _ = size(newDists)
    g = SimpleWeightedGraph(n)

    for i in 1:n
        for j in (i+1):n
            if newDists[i, j] > 0
                add_edge!(g, i, j, newDists[i, j])
            end
        end
    end

    g
end

function get_num_of_components(newDists)
    g = graph_from_mat(newDists)
    length(connected_components(g))
end

function reduce_graph(g)
    minDists = weights(g)
    newDists = deepcopy(minDists)
    oldDists = deepcopy(minDists)
    #minMax = mean(newDists) / 2
    #minMax = minimum(maximum(newDists, dims=2)) + 1
    #newDists[newDists .>= minMax] .= 0

    left = minimum(minDists)
    right = maximum(minDists)
    i = 0
    while right - left > 0.00001 && i < 100
        center = (left + right) / 2
        # @show left, center, right
        newDists = deepcopy(minDists)
        newDists[newDists .> center] .= 0
        # @show get_num_of_components(newDists)
        # @show connected_components(SimpleWeightedGraph(newDists))
        # @show left,center,right, get_num_of_components(newDists)
        if get_num_of_components(newDists) == 1
            right = center
            oldDists = deepcopy(newDists)
        else
            left = center
        end
        i += 1
    end

    if get_num_of_components(newDists) != 1
        return graph_from_mat(oldDists)
    end

    graph_from_mat(newDists)
end

function eccentricity_centrality(g)
    w = weights(g)

    [
        1 / maximum(w[:, i])
        for i in vertices(g)
    ]
end

function weighted_gravity(g)
    eig = Graphs.eigenvector_centrality(g)
    w = weights(g)

    [
        e * sum([degree(g, i)*degree(g, j) / w[j, i] for j in neighbors(g, i)])
        for (i, e) in zip(vertices(g), eig)
    ]
end

function betweenness_centrality_init(popSize, m, minDists)
    n, _ = size(minDists)

    g1 = SimpleWeightedGraph(n)

    for i in 1:n
        for j in (i+1):n
            if minDists[i, j] != 0
                add_edge!(g1, i, j, minDists[i, j])
            end
        end
    end

    g2 = reduce_graph(g1)


    centralities = Float64.(Graphs.closeness_centrality(g2))
    @show centralities
    centralities = maximum(centralities) .- centralities
    centralities ./= sum(centralities)

    [bc_single(centralities, m) for _ = 1:popSize]
end