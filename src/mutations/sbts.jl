sample(weights) = findfirst(cumsum(weights) .> rand())

function build_potential(N, M, D, Sol)
  P = zeros(N)

  for i in 1:N
    for j in 1:M
      P[i] += D[i, Sol[j]]
    end
  end

  P, minimum(P[Sol])
end

function run_sbts(Sol, NSol, P, D, N, M)
  NM = N - M


  Sol = Sol[sortperm(P[Sol])]
  NSol = NSol[sortperm(P[NSol])]

  best_fc = -9999999.0
  best_list = []

  # a) Evaluationg the neighborhood
  # Check the worst 30% of nodes within the solution
  for x in Int(floor(0.3*M)+1):-1:1
    # Compare them against the best 30% of nodes not in the solution
    for y in Int(floor(0.7*NM)):NM

      # Calculate the MaxMinSum with swapping Sol[x] with NSol[y]
      f_c = min(
        minimum([P[Sol[i]] - D[Sol[i], Sol[x]] + D[Sol[i], NSol[y]] for i in 1:(x-1)], init=9999999),
        P[NSol[y]] - D[NSol[y], Sol[x]],
        minimum([P[Sol[i]] - D[Sol[i], Sol[x]] + D[Sol[i], NSol[y]] for i in (x+1):M], init=9999999)
      )

      if f_c > best_fc
        best_fc = f_c
        best_list = [(x, y)]
      elseif f_c == best_fc && length(best_list) < 50
        push!(best_list, (x, y))
      end
    end
  end

  u, v = rand(best_list)

  tmp = Sol[u]
  Sol[u] = NSol[v]
  NSol[v] = tmp

  Sol
end

function sbts_mutation(N, Sol, D, partFitF=DispersionProblems.calculateSumdp)
  NSol = collect(setdiff(collect(1:N), Sol))
  M = length(Sol)

  P, _ = build_potential(N, M, D, Sol)

  run_sbts(Sol, NSol, P, D, N, M)
end
