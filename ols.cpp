#include <iostream>
#include <Eigen/Dense>
#include <fstream>
// load data
    Eigen::MatrixXd loadCSV(const std::string &path){
        std::ifstream file(path);
        std::string line;
        std::vector<double> values;
        int rows = 0;

        while (std::getline(file, line)) {
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, ',')) {
                values.push_back(std::stod(cell));
            }
            rows++;
        }

        int cols = values.size() / rows;

        Eigen::MatrixXd mat(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                mat(i, j) = values[i * cols + j];

        return mat;
    }

int main(){
    using namespace Eigen;



    Eigen::MatrixXd X_raw = loadCSV("X.csv"); // shape: n × k
    int n = X_raw.rows();
    int k = X_raw.cols();
    Eigen::VectorXd y = loadCSV("y.csv");

    Eigen::MatrixXd X(n, k + 1);
    X.col(0) = Eigen::VectorXd::Ones(n);
    X.rightCols(k) = X_raw;

    VectorXd beta = (X.transpose() * X).ldlt().solve(X.transpose() * y);

    std::cout << "Coeffs:\n" << beta << std::endl;

}