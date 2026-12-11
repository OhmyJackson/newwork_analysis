using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

public static class BusanOdEngine
{
    private const long Infinite = long.MaxValue / 4;

    private readonly record struct Arc(int U, int V, long Cost, int Road);
    private readonly record struct Anchor(int Road, long Position);
    private readonly record struct OD(Anchor Source, Anchor Target);
    private readonly record struct Deviation(int Node, int Spur, long Cost);

    private sealed class Graph
    {
        public readonly Arc[] Edges;
        public readonly int[][] Outgoing;
        public readonly int[][] Incoming;
        public readonly int[] Reverse;
        public readonly long[] Lengths;
        public readonly bool HasSeparateLengths;
        public readonly int Nodes;

        public Graph(string file)
        {
            var rows = File.ReadLines(file).Select(line => line.Split('\t')).ToArray();
            Edges = new Arc[rows.Length];
            Reverse = new int[rows.Length];
            Lengths = new long[rows.Length];
            HasSeparateLengths = rows[0].Length == 5;
            for (int i = 0; i < rows.Length; i++)
            {
                string[] row = rows[i];
                Edges[i] = new Arc(int.Parse(row[0]), int.Parse(row[1]), long.Parse(row[2]), i);
                Reverse[i] = int.Parse(row[3]);
                Lengths[i] = HasSeparateLengths ? long.Parse(row[4]) : Edges[i].Cost;
                if (Lengths[i] <= 0 || Edges[i].Cost <= 0)
                    throw new InvalidDataException("Nonpositive base length or routing cost");
            }
            for (int i = 0; i < Edges.Length; i++)
                if (Reverse[i] >= 0 && (Reverse[Reverse[i]] != i || Lengths[i] != Lengths[Reverse[i]]))
                    throw new InvalidDataException("Reverse links do not share consistent physical length");
            Nodes = Edges.Max(edge => Math.Max(edge.U, edge.V)) + 1;
            Outgoing = Index(Edges, Nodes, reverse: false);
            Incoming = Index(Edges, Nodes, reverse: true);
        }

        private static int[][] Index(Arc[] arcs, int nodes, bool reverse)
        {
            var lists = Enumerable.Range(0, nodes + 2).Select(_ => new List<int>()).ToArray();
            for (int i = 0; i < arcs.Length; i++)
                lists[reverse ? arcs[i].V : arcs[i].U].Add(i);
            return lists.Select(list => list.ToArray()).ToArray();
        }
    }

    private sealed class Totals
    {
        public readonly double[] Between;
        public readonly double[] FiniteSum;
        public readonly int[] Support;
        public readonly int[] NoAlternative;
        public readonly int[] EqualAlternative;

        public Totals(int size)
        {
            Between = new double[size];
            FiniteSum = new double[size];
            Support = new int[size];
            NoAlternative = new int[size];
            EqualAlternative = new int[size];
        }

        public void Add(int road, double probability, long first, long second)
        {
            Between[road] += probability;
            Support[road]++;
            if (second == Infinite)
                NoAlternative[road]++;
            else
            {
                FiniteSum[road] += (double)second / first;
                if (second == first)
                    EqualAlternative[road]++;
            }
        }

        public void Combine(Totals other)
        {
            for (int i = 0; i < Support.Length; i++)
            {
                Between[i] += other.Between[i];
                FiniteSum[i] += other.FiniteSum[i];
                Support[i] += other.Support[i];
                NoAlternative[i] += other.NoAlternative[i];
                EqualAlternative[i] += other.EqualAlternative[i];
            }
        }
    }

    private sealed class Worker
    {
        private readonly Graph graph;
        private readonly long[] distance;
        private readonly double[] suffixPaths;
        private readonly double[] prefixPaths;
        private readonly double[] excludingPaths;
        private readonly int[] settled;
        private readonly int[] pathIndex;
        private readonly int[] earliestSpur;
        private readonly bool[] disabled;
        private readonly List<int> disabledRoads = new();
        private readonly List<Arc> temporary = new();
        private readonly List<int>[] temporaryOutgoing;
        private readonly List<int>[] temporaryIncoming;
        private readonly List<int> pathNodes = new();
        private readonly List<Arc> pathArcs = new();
        private readonly PriorityQueue<int, long> reverseQueue = new();
        private readonly PriorityQueue<Deviation, long> deviations = new();
        private int settledCount;

        public Worker(Graph graph)
        {
            this.graph = graph;
            int n = graph.Nodes + 2;
            distance = new long[n];
            suffixPaths = new double[n];
            prefixPaths = new double[n];
            excludingPaths = new double[n];
            settled = new int[n];
            pathIndex = new int[n];
            earliestSpur = new int[n];
            disabled = new bool[graph.Edges.Length];
            temporaryOutgoing = new List<int>[n];
            temporaryIncoming = new List<int>[n];
        }

        private Anchor Canonical(Anchor anchor)
        {
            int reverse = graph.Reverse[anchor.Road];
            return reverse >= 0 && reverse < anchor.Road
                ? new Anchor(reverse, graph.Lengths[anchor.Road] - anchor.Position)
                : anchor;
        }

        private int NodeAtEnd(Anchor anchor, int virtualNode)
        {
            Arc arc = graph.Edges[anchor.Road];
            if (anchor.Position == 0) return arc.U;
            if (anchor.Position == graph.Lengths[anchor.Road]) return arc.V;
            return virtualNode;
        }

        private long CostAt(int road, long position)
        {
            return graph.HasSeparateLengths ? (long)Math.Round((decimal)graph.Edges[road].Cost * position / graph.Lengths[road]) : position;
        }

        private void AddArc(int u, int v, long cost, int road)
        {
            if (cost <= 0) throw new InvalidDataException("Nonpositive split edge length");
            int i = temporary.Count;
            temporary.Add(new Arc(u, v, cost, road));
            (temporaryOutgoing[u] ??= new List<int>()).Add(i);
            (temporaryIncoming[v] ??= new List<int>()).Add(i);
        }

        private void Split(int road, int firstNode, long firstPosition, int secondNode = -1, long secondPosition = -1)
        {
            Arc arc = graph.Edges[road];
            disabled[road] = true;
            disabledRoads.Add(road);
            if (secondNode >= 0 && secondPosition < firstPosition)
            {
                (firstNode, secondNode) = (secondNode, firstNode);
                (firstPosition, secondPosition) = (secondPosition, firstPosition);
            }
            long firstCost = CostAt(road, firstPosition);
            AddArc(arc.U, firstNode, firstCost, road);
            if (secondNode < 0)
                AddArc(firstNode, arc.V, arc.Cost - firstCost, road);
            else
            {
                long secondCost = CostAt(road, secondPosition);
                AddArc(firstNode, secondNode, secondCost - firstCost, road);
                AddArc(secondNode, arc.V, arc.Cost - secondCost, road);
            }
        }

        private void SplitBoth(Anchor first, int firstNode, Anchor second, int secondNode = -1)
        {
            Split(first.Road, firstNode, first.Position, secondNode, second.Position);
            int reverse = graph.Reverse[first.Road];
            if (reverse >= 0)
            {
                long length = graph.Lengths[first.Road];
                Split(reverse, firstNode, length - first.Position, secondNode, length - second.Position);
            }
        }

        private void ClearTemporary()
        {
            foreach (Arc arc in temporary)
            {
                temporaryOutgoing[arc.U].Clear();
                temporaryIncoming[arc.V].Clear();
            }
            temporary.Clear();
            foreach (int road in disabledRoads) disabled[road] = false;
            disabledRoads.Clear();
        }

        private IEnumerable<Arc> Outgoing(int node)
        {
            foreach (int i in graph.Outgoing[node])
                if (!disabled[i]) yield return graph.Edges[i];
            List<int> list = temporaryOutgoing[node];
            if (list != null)
                foreach (int i in list) yield return temporary[i];
        }

        private void Relax(Arc arc, long current, double paths)
        {
            long next = current + arc.Cost;
            if (next < distance[arc.U])
            {
                distance[arc.U] = next;
                suffixPaths[arc.U] = paths;
                reverseQueue.Enqueue(arc.U, next);
            }
            else if (next == distance[arc.U])
                suffixPaths[arc.U] += paths;
        }

        private void FindDistances(int target)
        {
            Array.Fill(distance, Infinite);
            Array.Clear(suffixPaths);
            settledCount = 0;
            distance[target] = 0;
            suffixPaths[target] = 1;
            reverseQueue.Enqueue(target, 0);
            while (reverseQueue.TryDequeue(out int node, out long current))
            {
                if (current != distance[node]) continue;
                settled[settledCount++] = node;
                double paths = suffixPaths[node];
                foreach (int i in graph.Incoming[node])
                    if (!disabled[i]) Relax(graph.Edges[i], current, paths);
                List<int> list = temporaryIncoming[node];
                if (list != null)
                    foreach (int i in list) Relax(temporary[i], current, paths);
            }
        }

        private bool Tight(Arc edge) => distance[edge.U] != Infinite && distance[edge.U] == edge.Cost + distance[edge.V];

        private void FindUniquePath(int source, int target)
        {
            Array.Fill(pathIndex, -1);
            pathNodes.Clear();
            pathArcs.Clear();
            int node = source;
            while (node != target)
            {
                pathIndex[node] = pathNodes.Count;
                pathNodes.Add(node);
                Arc arc = Outgoing(node).First(Tight);
                pathArcs.Add(arc);
                node = arc.V;
            }
            pathIndex[target] = pathNodes.Count;
            pathNodes.Add(target);
        }

        private void QueueDeviation(Arc arc, int spur, long soFar)
        {
            if (distance[arc.V] == Infinite) return;
            int after = pathIndex[arc.V];
            if (after >= 0 && after <= spur) return;
            long cost = soFar + arc.Cost;
            deviations.Enqueue(new Deviation(arc.V, spur, cost), cost + distance[arc.V]);
        }

        // Every distinct simple alternative leaves the shortest path and next
        // meets it at a later vertex, or contains an excursion with that property.
        // Use the shortest prefix/suffix and search exactly over these excursions.
        private long SecondShortest(long first)
        {
            deviations.Clear();
            Array.Fill(earliestSpur, int.MaxValue);
            for (int i = 0; i < pathArcs.Count; i++)
                foreach (Arc arc in Outgoing(pathNodes[i]))
                    if (arc != pathArcs[i]) QueueDeviation(arc, i, first - distance[arc.U]);

            while (deviations.TryDequeue(out Deviation state, out long lowerBound))
            {
                if (pathIndex[state.Node] > state.Spur) return lowerBound;
                // Heap order gives nondecreasing cost for states at the same node.
                // An earlier departure can use every later exit available to this one.
                if (earliestSpur[state.Node] <= state.Spur) continue;
                earliestSpur[state.Node] = state.Spur;
                foreach (Arc arc in Outgoing(state.Node)) QueueDeviation(arc, state.Spur, state.Cost);
            }
            return Infinite;
        }

        private void CountTiedPaths(int source, int target, long first, Totals totals)
        {
            Array.Clear(prefixPaths);
            prefixPaths[source] = 1;
            double total = suffixPaths[source];
            var dag = new List<Arc>();
            var roads = new Dictionary<int, (double Contribution, int Occurrences)>();
            for (int i = settledCount - 1; i >= 0; i--)
            {
                int node = settled[i];
                double prefixes = prefixPaths[node];
                if (prefixes == 0) continue;
                foreach (Arc arc in Outgoing(node))
                {
                    if (!Tight(arc)) continue;
                    prefixPaths[arc.V] += prefixes;
                    dag.Add(arc);
                    roads.TryGetValue(arc.Road, out var value);
                    roads[arc.Road] = (value.Contribution + prefixes * suffixPaths[arc.V] / total, value.Occurrences + 1);
                }
            }
            foreach (var pair in roads)
            {
                double contribution = pair.Value.Contribution;
                if (pair.Value.Occurrences > 1)
                {
                    // Two virtual fragments of an original link can appear in one
                    // shortest path. Compute the union probability for that link.
                    Array.Clear(excludingPaths);
                    excludingPaths[source] = 1;
                    foreach (Arc arc in dag)
                        if (arc.Road != pair.Key) excludingPaths[arc.V] += excludingPaths[arc.U];
                    contribution = 1 - excludingPaths[target] / total;
                }
                totals.Add(pair.Key, Math.Clamp(contribution, 0, 1), first, first);
            }
        }

        private (int Source, int Target) PrepareAnchors(OD od)
        {
            ClearTemporary();
            Anchor from = Canonical(od.Source);
            Anchor to = Canonical(od.Target);
            int source = NodeAtEnd(from, graph.Nodes);
            int target = NodeAtEnd(to, graph.Nodes + 1);
            if (source == target || from == to) return (source, source);
            bool sourceInternal = source == graph.Nodes;
            bool targetInternal = target == graph.Nodes + 1;
            if (sourceInternal && targetInternal && from.Road == to.Road)
                SplitBoth(from, source, to, target);
            else
            {
                if (sourceInternal) SplitBoth(from, source, default);
                if (targetInternal) SplitBoth(to, target, default);
            }

            return (source, target);
        }

        public string Evaluate(OD od, Totals totals)
        {
            (int source, int target) = PrepareAnchors(od);
            if (source == target) return "same_location,,,";
            FindDistances(target);
            long first = distance[source];
            if (first == Infinite) return "unreachable,,,";
            double paths = suffixPaths[source];
            if (paths > 1)
            {
                CountTiedPaths(source, target, first, totals);
                return FormattableString.Invariant($"finite,{first},{first},{paths:R}");
            }
            FindUniquePath(source, target);
            long second = SecondShortest(first);
            foreach (int road in pathArcs.Select(arc => arc.Road).Distinct())
                totals.Add(road, 1, first, second);
            return second == Infinite ? FormattableString.Invariant($"no_alternative,{first},,1")
                : FormattableString.Invariant($"finite,{first},{second},1");
        }
    }

    private static OD[] ReadSamples(string samplesPath)
    {
        return File.ReadLines(samplesPath).Select(line => line.Split('\t')).Select(row => new OD(
            new Anchor(int.Parse(row[0]), long.Parse(row[1])), new Anchor(int.Parse(row[2]), long.Parse(row[3])))).ToArray();
    }

    public static void Run(string graphPath, string samplesPath, string edgeOutput, string odOutput, int threads)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        var graph = new Graph(graphPath);
        var samples = ReadSamples(samplesPath);
        if (samples.Length == 0) throw new InvalidDataException("No OD pairs supplied");
        threads = Math.Clamp(threads, 1, samples.Length);
        var local = new Totals[threads];
        var rows = new string[samples.Length];
        int done = 0;
        Parallel.For(0, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, workerIndex =>
        {
            var worker = new Worker(graph);
            var totals = new Totals(graph.Edges.Length);
            local[workerIndex] = totals;
            for (int i = workerIndex; i < samples.Length; i += threads)
            {
                rows[i] = FormattableString.Invariant($"{i + 1},{worker.Evaluate(samples[i], totals)}");
                int finished = System.Threading.Interlocked.Increment(ref done);
                if (finished % 500 == 0) Console.WriteLine($"{finished:N0}/{samples.Length:N0} OD pairs");
            }
        });

        var combined = local[0];
        for (int i = 1; i < threads; i++) combined.Combine(local[i]);
        using (var writer = new StreamWriter(edgeOutput))
        {
            writer.WriteLine("edge_index,betweenness_sum,od_support,no_alternative_od,equal_alternative_od,finite_force_sum");
            for (int i = 0; i < graph.Edges.Length; i++)
                writer.WriteLine(FormattableString.Invariant($"{i},{combined.Between[i]:R},{combined.Support[i]},{combined.NoAlternative[i]},{combined.EqualAlternative[i]},{combined.FiniteSum[i]:R}"));
        }
        using (var writer = new StreamWriter(odOutput))
        {
            writer.WriteLine(graph.HasSeparateLengths ? "od_id,status,l1_us,l2_us,shortest_path_count" : "od_id,status,l1_mm,l2_mm,shortest_path_count");
            foreach (string row in rows) writer.WriteLine(row);
        }
    }
}
