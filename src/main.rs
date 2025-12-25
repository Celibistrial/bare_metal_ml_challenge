use std::fs::File;
use std::io::{BufRead, BufReader};

#[derive(Debug)]
struct LogisticRegression {
    weights: Vec<f64>,
    bias: f64,
    lr: f64,
    epochs: usize,
    lambda: f64,
}

impl LogisticRegression {
    fn new(num_features: usize, lr: f64, epochs: usize, lambda: f64) -> Self {
        Self {
            weights: vec![0.0; num_features],
            bias: 0.0,
            lr,
            epochs,
            lambda,
        }
    }

    fn sigmoid(&self, z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    fn linear(&self, x: &[f64]) -> f64 {
        let mut z = self.bias;
        for (w, xi) in self.weights.iter().zip(x.iter()) {
            z += w * xi;
        }
        z
    }

    fn predict_probability(&self, x: &[f64]) -> f64 {
        self.sigmoid(self.linear(x))
    }

    fn predict(&self, x: &[f64]) -> i32 {
        if self.predict_probability(x) >= 0.5 {
            1
        } else {
            0
        }
    }
    // lowk there was no clue to write this out cuz the grad descent does not need it
    // just kinda cool to look at the cross entropy loss
    fn binary_cross_entropy(&self, y: f64, y_hat: f64) -> f64 {
        let nan_go_awayyyy = 1e-15;
        let y_hat = y_hat.clamp(nan_go_awayyyy, 1.0 - nan_go_awayyyy);
        -(y * y_hat.ln() + (1.0 - y) * (1.0 - y_hat).ln())
    }
    fn fit(
        &mut self,
        x_train: &[Vec<f64>],
        y_train: &[f64],
        x_val: &[Vec<f64>],
        y_val: &[f64],
        patience: usize,
    ) {
        let n_samples = x_train.len();
        let n_features = self.weights.len();

        let mut best_val_acc = 0.0;
        let mut patience_counter = 0;

        let mut best_weights = self.weights.clone();
        let mut best_bias = self.bias;

        for epoch in 0..self.epochs {
            let mut dw = vec![0.0; n_features];
            let mut db = 0.0;
            let mut total_loss = 0.0;

            for i in 0..n_samples {
                let z = self.linear(&x_train[i]);
                let y_hat = self.sigmoid(z);

                total_loss += self.binary_cross_entropy(y_train[i], y_hat);

                let error = y_hat - y_train[i];

                for j in 0..n_features {
                    dw[j] += error * x_train[i][j];
                }

                db += error;
            }

            for j in 0..n_features {
                let l2_term = self.lambda * self.weights[j];
                self.weights[j] -= self.lr * (dw[j] / n_samples as f64 + l2_term);
            }
            self.bias -= self.lr * db / n_samples as f64;

            let val_acc = accuracy(self, x_val, y_val);

            if epoch % 10 == 0 {
                println!(
                    "Epoch {:4} | Train Loss {:.6} | Val Acc {:.2}%",
                    epoch,
                    total_loss / n_samples as f64,
                    val_acc * 100.0
                );
            }

            if val_acc > best_val_acc {
                best_val_acc = val_acc;
                best_weights = self.weights.clone();
                best_bias = self.bias;
                patience_counter = 0;
            } else {
                patience_counter += 1;
            }

            if patience_counter >= patience {
                println!(
                    "Early stopping at epoch {} | Best Val Acc {:.2}%",
                    epoch,
                    best_val_acc * 100.0
                );
                break;
            }
        }

        self.weights = best_weights;
        self.bias = best_bias;
    }
}

#[derive(Debug)]
struct StandardScaler {
    mean: Vec<f64>,
    std: Vec<f64>,
    mask: Vec<bool>,
}

impl StandardScaler {
    fn fit(x: &[Vec<f64>], normalize_cols: &[usize]) -> Self {
        let n_features = x[0].len();
        let mut mask = vec![false; n_features];

        for &j in normalize_cols {
            mask[j] = true;
        }

        let mut mean = vec![0.0; n_features];
        let mut std = vec![1.0; n_features];

        let n_samples = x.len();

        for j in 0..n_features {
            if !mask[j] {
                continue;
            }

            for row in x {
                mean[j] += row[j];
            }
            mean[j] /= n_samples as f64;

            for row in x {
                std[j] += (row[j] - mean[j]).powi(2);
            }
            std[j] = (std[j] / n_samples as f64).sqrt() + 1e-8;
        }

        Self { mean, std, mask }
    }

    fn transform(&self, x: &mut Vec<Vec<f64>>) {
        for row in x {
            for j in 0..row.len() {
                if self.mask[j] {
                    row[j] = (row[j] - self.mean[j]) / self.std[j];
                }
            }
        }
    }
}

fn load_csv(path: &str) -> (Vec<Vec<f64>>, Vec<f64>) {
    let file = File::open(path).expect("CSV File does not exist");
    let reader = BufReader::new(file);

    let mut x = Vec::new();
    let mut y = Vec::new();

    for (i, line) in reader.lines().enumerate() {
        let line = line.expect("Failed to read line");

        if i == 0 {
            continue;
        }

        let values: Vec<f64> = line
            .split(',')
            .map(|v| {
                v.trim()
                    .parse::<f64>()
                    .expect("Expected only numbers, did yall add text ???")
            })
            .collect();

        let (features, label) = values.split_at(values.len() - 1);
        x.push(features.to_vec());
        y.push(label[0]);
    }

    (x, y)
}
fn train_val_test_split(
    x: &Vec<Vec<f64>>,
    y: &Vec<f64>,
    train_frac: f64,
    val_frac: f64,
) -> (
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<f64>,
) {
    let n = x.len();

    let train_size = (n as f64 * train_frac) as usize;
    let val_size = (n as f64 * val_frac) as usize;
    let test_size = n - train_size - val_size;

    let x_train = x[..train_size].to_vec();
    let y_train = y[..train_size].to_vec();

    let x_val = x[train_size..train_size + val_size].to_vec();
    let y_val = y[train_size..train_size + val_size].to_vec();

    let x_test = x[train_size + val_size..train_size + val_size + test_size].to_vec();
    let y_test = y[train_size + val_size..train_size + val_size + test_size].to_vec();

    (x_train, y_train, x_val, y_val, x_test, y_test)
}

fn accuracy(model: &LogisticRegression, x: &[Vec<f64>], y: &[f64]) -> f64 {
    let mut correct = 0;
    for i in 0..x.len() {
        let pred = model.predict(&x[i]) as f64;
        if pred == y[i] {
            correct += 1;
        }
    }
    correct as f64 / x.len() as f64
}
fn average_binary_cross_entropy(model: &LogisticRegression, x: &[Vec<f64>], y: &[f64]) -> f64 {
    let mut total_loss = 0.0;

    for i in 0..x.len() {
        let y_hat = model.predict_probability(&x[i]);
        total_loss += model.binary_cross_entropy(y[i], y_hat);
    }

    total_loss / x.len() as f64
}

fn one_hot_encode(specs: &[(usize, usize, usize)], x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut specs = specs.to_vec();
    specs.sort_by_key(|(col, _, _)| *col);

    let mut encoded = Vec::with_capacity(x.len());

    for row in x {
        let mut new_row = Vec::new();
        let mut spec_idx = 0;

        for col_idx in 0..row.len() {
            if spec_idx < specs.len() && specs[spec_idx].0 == col_idx {
                let (_, num_classes, min_val) = specs[spec_idx];
                let value = row[col_idx];

                let class = match col_idx {
                    // weird ahh case for restcg
                    6 => {
                        if value == 0.0 {
                            0
                        } else {
                            1
                        }
                    }
                    _ => {
                        let raw = value as isize;
                        (raw - min_val as isize) as usize
                    }
                };

                assert!(
                    class < num_classes,
                    "\n\nInvalid category {} in column {}\nThis means that my one-hot encoding function has failed , perhaps there are more categories in your testing data then you had provided in the sample data\n\n",
                    value,
                    col_idx
                );

                for i in 0..num_classes {
                    new_row.push(if i == class { 1.0 } else { 0.0 });
                }

                spec_idx += 1;
            } else {
                new_row.push(row[col_idx]);
            }
        }

        encoded.push(new_row);
    }

    encoded
}
fn main() {
    let (x, y) = load_csv("data.csv");

    const NORMALIZE_COLS: &[usize] = &[
        0, // age
        3, // trestbps
        4, // chol
        7, // thalach
        9, // oldpeak
    ];

    const ONE_HOT_ENCODE: &[(usize, usize, usize)] = &[
        (1, 2, 0),  // sex     0,1
        (2, 4, 0),  // cp      0,1,2,3
        (5, 2, 0),  // fbs     0,1
        (6, 2, 0),  // restcg  0,2
        (8, 2, 0),  // exang   0,1
        (10, 3, 0), // slope   0,1,2
        (11, 4, 0), // ca      0,1,2,3
        (12, 3, 1), // thal    1,2,3
    ];

    let (mut x_train, y_train, mut x_val, y_val, mut x_test, y_test) =
        train_val_test_split(&x, &y, 0.7, 0.2);

    let scaler = StandardScaler::fit(&x_train, NORMALIZE_COLS);

    scaler.transform(&mut x_train);
    scaler.transform(&mut x_val);
    scaler.transform(&mut x_test);

    let x_train = one_hot_encode(ONE_HOT_ENCODE, &x_train);
    let x_val = one_hot_encode(ONE_HOT_ENCODE, &x_val);
    let x_test = one_hot_encode(ONE_HOT_ENCODE, &x_test);

    let num_features = x_train[0].len();
    let mut model = LogisticRegression::new(num_features, 0.01, 100_000, 0.001);

    model.fit(&x_train, &y_train, &x_val, &y_val, 10_000);

    println!(
        "Test accuracy: {:.2}% \nTest loss: {:.6}",
        accuracy(&model, &x_test, &y_test) * 100.0,
        average_binary_cross_entropy(&model, &x_test, &y_test)
    );
}
