module Genetic

using ..DispersionProblems
using Graphs
using SimpleWeightedGraphs
using Folds
using Base.Iterators
using Random
using Statistics

include("../utils/graph_utils.jl")

function get_candidates(n, v)
    a = collect(1:n)

    collect(setdiff(Set(a), Set(v)))
end


include("../crossovers/naive.jl")
include("../crossovers/sbts_like.jl")
include("../crossovers/sbts_sane.jl")
include("../crossovers/greedy_like.jl")
include("../crossovers/inception.jl")
include("../crossovers/furthest_n_random.jl")

include("../crossover_selection/random.jl")
include("../crossover_selection/fitness_roulette.jl")

include("../mutations/random.jl")
include("../mutations/sbts_sane.jl")
include("../mutations/sbts.jl")
include("../mutations/change_to_close.jl")
include("../mutations/combiner.jl")
include("../mutations/max_fitf_pair.jl")
include("../mutations/shift_all.jl")
include("../mutations/worst_to_random.jl")
include("../mutations/bad_roulette_to_random.jl")
include("../mutations/worst_p_to_random.jl")

include("../inits/random_init.jl")
include("../inits/high_sum.jl")
include("../inits/alternate_min_max.jl")
include("../inits/betweenness_centrality.jl")


struct GeneticSettings
    populationSize::Integer
    mutationRate::Float64
    crossoverRate::Float64
    elitRate::Float64
    crossoverAlg::Function
    crossoverSelAlg::Function
    mutationAlg::Function
    initAlg::Function
end

struct RunSettings
    minDists::Any
    k::Integer
    numberOfIterations::Integer
    logging::Bool
    RunSettings(minDists, k, numberOfIterations) = new(minDists, k, numberOfIterations, "")
    RunSettings(minDists, k, numberOfIterations, logging) =
        new(minDists, k, numberOfIterations, logging)
end

include("ga/simple.jl")
include("ga/perturbation.jl")
include("ga/perturbation_best.jl")
include("ga/restart.jl")
include("ga/dual.jl")
include("ga/annealing_like.jl")
include("ga/three_obj.jl")
include("ga/centrality_roulette.jl")
include("ga/simple_heavy_logging.jl")

end