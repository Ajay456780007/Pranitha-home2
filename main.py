from Sub_Functions.Plot import ALL_GRAPH_PLOT
from Sub_Functions.Read_data import Read_data
from Sub_Functions.Analysis import Analysis
from Sub_Functions.Evaluate import open_popup

DB = ["NAB"]

Choose = open_popup("Do you need complete Execution:?")

if Choose == "Yes":

    for i in range(len(DB)):

        Read_data(DB[i])

        TP = Analysis(DB[i])

        TP.COMP_Analysis()

        # TP.PERF_Analysis()

        plot = ALL_GRAPH_PLOT()

        plot.GRAPH_RESULT(DB[i])

else:

    for i in range(len(DB)):
        plot = ALL_GRAPH_PLOT()

        plot.GRAPH_RESULT(DB[i])
