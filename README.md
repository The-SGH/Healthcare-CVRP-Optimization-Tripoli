# Healthcare CVRP Optimization

A healthcare distribution optimization project built using Google OR-Tools to solve a multi-fleet Capacitated Vehicle Routing Problem (CVRP) with ambient and cold-chain deliveries.

## Problem

The network consists of:

- 1 central medical supply depot
- 10 healthcare facilities
- Ambient medical products
- Temperature-sensitive cold-chain products

The objective is to generate feasible delivery routes while satisfying vehicle capacity, route duration, and scheduling constraints.

## Dataset Development

The original dataset represented a standard healthcare CVRP with a single vehicle fleet and aggregate facility demand.

To better reflect pharmaceutical distribution operations, the dataset was extended by:

- Splitting facility demand into ambient and cold-chain categories
- Introducing a dedicated refrigerated fleet
- Defining separate vehicle capacities for ambient and cold-chain transport
- Adding inter-fleet scheduling constraints

These modifications transformed the problem into a multi-fleet healthcare routing problem.

## Approach

### Phase 1 – Ambient Fleet Routing

A CVRP model is solved for the ambient fleet to determine:

- Vehicle routes
- Facility arrival times
- Vehicle utilization
- Distance travelled

Constraints:

- Vehicle capacities
- Route duration limits
- Driver shift limits

### Phase 2 – Cold-Chain Routing

A second CVRP model is solved for refrigerated vehicles.

Facility arrival times generated in Phase 1 are used as inputs to coordinate cold-chain deliveries.

### Staggered Delivery Scheduling

To avoid simultaneous unloading operations, a staggered delivery framework was implemented.

For each facility, refrigerated vehicles are prevented from arriving within ±15 minutes of the corresponding ambient delivery.

This creates coordinated delivery schedules across both fleets while maintaining route feasibility.

## Fleet Configuration

| Fleet | Vehicles | Capacity |
|---------|---------|---------|
| Ambient | 15 | 6,000 units |
| Refrigerated | 5 | 2,200 units |

## Technologies

- Python
- Google OR-Tools
- OpenPyXL
- Excel

## Repository Structure

```text
Healthcare-CVRP-Optimization/
│
├── main.py
├── Tripoli_Healthcare_CVRP.xlsx
├── requirements.txt
└── README.md
```

## Running the Model

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python main.py
```

## Author

Srijan Ghosh  
Industrial & Systems Engineering  
IIT Kharagpur