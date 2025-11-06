from typing import Tuple, List, TypedDict, Callable
import math


class FromNode(TypedDict):
    index: int
    ratio: float


class Node(TypedDict):
    from_node: List[FromNode]
    bias: float


class LayerBase(TypedDict, total=False):
    activation_node: Callable[[float], float]
    activation_list: Callable[[List[float]], List[float]]


class Layer(LayerBase):
    layers: List["Node"]


class Activation:
    @staticmethod
    def linear(x: float) -> float:
        return x

    @staticmethod
    def reLU(x: float) -> float:
        return max(0, x)

    @staticmethod
    def sigmoid(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @staticmethod
    def softmax(x_list: List[float]) -> List[float]:
        max_x = max(x_list)  # 減去最大值，避免 overflow
        exp_vals = [math.exp(x - max_x) for x in x_list]
        total = sum(exp_vals)
        return [v / total for v in exp_vals]


class Loss:
    @staticmethod
    def mse(*, expects: Tuple[float, ...], outputs: List[float]) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = sum((e - o) ** 2 for e, o in zip(expects, outputs)) / len(expects)
        return loss

    @staticmethod
    def binary_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        length = 1 if len(expects) > 1 else len(expects)

        loss = (
            -sum(
                e * math.log(o) + (1 - e) * math.log(1 - o)
                for e, o in zip(expects, outputs)
            )
            / length
        )
        return loss

    @staticmethod
    def categorical_cross_entropy(
        *, expects: Tuple[float, ...], outputs: List[float]
    ) -> float:
        if len(expects) != len(outputs):
            raise ValueError("expects and outputs must have the same length")

        loss = -sum(e * math.log(o) for e, o in zip(expects, outputs))
        return loss


class Network:
    def __init__(
        self,
        *,
        layers: List[Layer],
    ):
        self.inputs: Tuple[float, ...] = tuple()
        self.layers = layers

    def setInputs(self, *, inputs: Tuple[float, float]) -> None:
        self.inputs = inputs

    def forward(
        self,
    ) -> List[float]:
        results = list(self.inputs)

        for layer in self.layers:
            # 計算每個 node
            z_values: List[float] = [
                sum(
                    results[from_node["index"]] * from_node["ratio"]
                    for from_node in node["from_node"]
                )
                + node["bias"]
                for node in layer["layers"]
            ]

            # 根據 layer 的 activation 型別進行轉換
            if "activation_node" in layer:
                activation_fn = layer["activation_node"]
                tmpResult = [activation_fn(z) for z in z_values]

            elif "activation_list" in layer:
                activation_fn = layer["activation_list"]
                tmpResult = activation_fn(z_values)

            else:
                tmpResult = z_values

            results = tmpResult

        return results


def main():
    # model1
    nn1 = Network(
        layers=[
            {
                "activation_node": Activation.reLU,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.2},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6},
                            {"index": 1, "ratio": -0.6},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "activation_node": Activation.linear,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8},
                            {"index": 1, "ratio": -0.5},
                        ],
                        "bias": 0.6,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.4},
                            {"index": 1, "ratio": 0.5},
                        ],
                        "bias": -0.25,
                    },
                ],
            },
        ]
    )

    # model2
    nn2 = Network(
        layers=[
            {
                "activation_node": Activation.reLU,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.2},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6},
                            {"index": 1, "ratio": -0.6},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "activation_node": Activation.sigmoid,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8},
                            {"index": 1, "ratio": 0.4},
                        ],
                        "bias": -0.5,
                    },
                ],
            },
        ]
    )

    # model3
    nn3 = Network(
        layers=[
            {
                "activation_node": Activation.reLU,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.2},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6},
                            {"index": 1, "ratio": -0.6},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "activation_node": Activation.sigmoid,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8},
                            {"index": 1, "ratio": -0.4},
                        ],
                        "bias": 0.6,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.4},
                        ],
                        "bias": 0.5,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.3},
                            {"index": 1, "ratio": 0.75},
                        ],
                        "bias": -0.5,
                    },
                ],
            },
        ]
    )

    # model4
    nn4 = Network(
        layers=[
            {
                "activation_node": Activation.reLU,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.2},
                        ],
                        "bias": 0.3,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.6},
                            {"index": 1, "ratio": -0.6},
                        ],
                        "bias": 0.25,
                    },
                ],
            },
            {
                "activation_list": Activation.softmax,
                "layers": [
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.8},
                            {"index": 1, "ratio": -0.4},
                        ],
                        "bias": 0.6,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.5},
                            {"index": 1, "ratio": 0.4},
                        ],
                        "bias": 0.5,
                    },
                    {
                        "from_node": [
                            {"index": 0, "ratio": 0.3},
                            {"index": 1, "ratio": 0.75},
                        ],
                        "bias": -0.5,
                    },
                ],
            },
        ]
    )

    # task1
    print("------ model1 ------")
    nn1.setInputs(inputs=(1.5, 0.5))
    outputs1_1 = nn1.forward()
    total_loss1_1 = Loss.mse(expects=(0.8, 1), outputs=outputs1_1)

    nn1.setInputs(inputs=(0, 1))
    outputs1_2 = nn1.forward()
    total_loss1_2 = Loss.mse(expects=(0.5, 0.5), outputs=outputs1_2)

    print("Outputs", outputs1_1)
    print("Total Loss", total_loss1_1)
    print("Outputs", outputs1_2)
    print("Total Loss", total_loss1_2)

    # task2
    print()
    print("------ model2 ------")
    nn2.setInputs(inputs=(0.75, 1.25))
    outputs2_1 = nn2.forward()
    total_loss2_1 = Loss.binary_cross_entropy(expects=(1,), outputs=outputs2_1)

    nn2.setInputs(inputs=(-1, 0.5))
    outputs2_2 = nn2.forward()
    total_loss2_2 = Loss.binary_cross_entropy(expects=(0,), outputs=outputs2_2)

    print("Outputs", outputs2_1)
    print("Total Loss", total_loss2_1)
    print("Outputs", outputs2_2)
    print("Total Loss", total_loss2_2)

    # task3
    print()
    print("------ model3 ------")
    nn3.setInputs(inputs=(1.5, 0.5))
    outputs3_1 = nn3.forward()
    total_loss3_1 = Loss.binary_cross_entropy(expects=(1, 0, 1), outputs=outputs3_1)

    nn3.setInputs(inputs=(0, 1))
    outputs3_2 = nn3.forward()
    total_loss3_2 = Loss.binary_cross_entropy(expects=(1, 1, 0), outputs=outputs3_2)

    print("Outputs", outputs3_1)
    print("Total Loss", total_loss3_1)
    print("Outputs", outputs3_2)
    print("Total Loss", total_loss3_2)

    # task4
    print()
    print("------ model4 ------")
    nn4.setInputs(inputs=(1.5, 0.5))
    outputs4_1 = nn4.forward()
    total_loss4_1 = Loss.categorical_cross_entropy(
        expects=(1, 0, 0), outputs=outputs4_1
    )

    nn4.setInputs(inputs=(0, 1))
    outputs4_2 = nn4.forward()
    total_loss4_2 = Loss.categorical_cross_entropy(
        expects=(0, 0, 1), outputs=outputs4_2
    )

    print("Outputs", outputs4_1)
    print("Total Loss", total_loss4_1)
    print("Outputs", outputs4_2)
    print("Total Loss", total_loss4_2)


if __name__ == "__main__":
    main()
