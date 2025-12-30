package com.oracle.dev.jdbc;

import java.sql.SQLException;
import java.util.logging.Level;
import java.util.logging.Logger;

import org.tribuo.DataSource;
import org.tribuo.Dataset;
import org.tribuo.Model;
import org.tribuo.MutableDataset;
import org.tribuo.Trainer;
import org.tribuo.classification.Label;
import org.tribuo.classification.LabelFactory;
import org.tribuo.classification.evaluation.LabelEvaluation;
import org.tribuo.classification.evaluation.LabelEvaluator;
import org.tribuo.classification.liblinear.LibLinearClassificationTrainer;
import org.tribuo.data.columnar.ResponseProcessor;
import org.tribuo.data.columnar.RowProcessor;
import org.tribuo.data.columnar.processors.field.DoubleFieldProcessor;
import org.tribuo.data.columnar.processors.response.FieldResponseProcessor;
import org.tribuo.data.sql.SQLDBConfig;
import org.tribuo.data.sql.SQLDataSource;
import org.tribuo.evaluation.TrainTestSplitter;

public class IrisClassification {

  private static final Logger logger = Logger.getLogger(IrisClassification.class.getName());

  public static void main(String[] args) throws Exception {

    logger.info("Classification with the Tribuo Java library, JDBC and the Iris dataset");

    try {
      // Create JDBC DataSource
      DataSource<Label> dataSource = createJdbcDatasource();

      // Split dataset and get train/test sets
      Dataset<Label>[] datasets = splitDataSet(dataSource);
      Dataset<Label> trainSet = datasets[0];
      Dataset<Label> testSet = datasets[1];

      // Train the model
      Model<Label> model = trainLibLinearModel(trainSet);

      // Evaluate the model
      evaluateLibLinearModel(model, trainSet, testSet);

    } catch (SQLException e) {
      logger.log(Level.SEVERE, "Database connection error: " + e.getMessage(), e);
      throw e;
    }
  }

  private static DataSource<Label> createJdbcDatasource() throws SQLException {
    // Create SQLDataSource using JDBC connection details
    String sqlQuery = "SELECT SEPALLENGTHCM, SEPALWIDTHCM, PETALLENGTHCM, PETALWIDTHCM, SPECIES FROM IRIS";
    String jdbcUrl = "jdbc:oracle:thin:@localhost:1521/FREEPDB1";
    String username = System.getenv("DB_USERNAME");
    String password = System.getenv("DB_PASSWORD");
    SQLDBConfig dbConfig = new SQLDBConfig(jdbcUrl, username, password, java.util.Collections.emptyMap());

    // Create RowProcessor to handle the data transformation
    LabelFactory labelFactory = new LabelFactory();
    ResponseProcessor<Label> responseProcessor = new FieldResponseProcessor<>("SPECIES", "UNKNOWN", labelFactory);
    RowProcessor<Label> rowProcessor = new RowProcessor.Builder<Label>()
        .addFieldProcessor(new DoubleFieldProcessor("SEPALLENGTHCM"))
        .addFieldProcessor(new DoubleFieldProcessor("SEPALWIDTHCM"))
        .addFieldProcessor(new DoubleFieldProcessor("PETALLENGTHCM"))
        .addFieldProcessor(new DoubleFieldProcessor("PETALWIDTHCM")).build(responseProcessor);

    DataSource<Label> dataSource = new SQLDataSource<>(sqlQuery, dbConfig, labelFactory, rowProcessor, true);
    return dataSource;
  }

  private static Dataset<Label>[] splitDataSet(DataSource<Label> dataSource) {
    // Split the dataset into training (70%) and testing (30%)
    TrainTestSplitter<Label> splitter = new TrainTestSplitter<>(dataSource, 0.7, 1234L);
    Dataset<Label> trainSet = new MutableDataset<>(splitter.getTrain());
    Dataset<Label> testSet = new MutableDataset<>(splitter.getTest());

    // Log dataset information
    logger.info(String.format("Train Size: %d, Features: %d, Classes: %s", trainSet.size(),
        trainSet.getFeatureMap().size(), trainSet.getOutputInfo().getDomain()));

    logger.info(String.format("Test Size: %d, Features: %d, Classes: %s", testSet.size(),
        testSet.getFeatureMap().size(), testSet.getOutputInfo().getDomain()));

    @SuppressWarnings("unchecked")
    Dataset<Label>[] result = new Dataset[] { trainSet, testSet };
    return result;
  }

  private static Model<Label> trainLibLinearModel(Dataset<Label> trainSet) {
    // Train the model using LibLinear
    Trainer<Label> trainer = new LibLinearClassificationTrainer();
    logger.info("Training the model...");
    Model<Label> model = trainer.train(trainSet);
    return model;
  }

  private static void evaluateLibLinearModel(Model<Label> model, Dataset<Label> trainSet, Dataset<Label> testSet) {
    // Evaluate model on train and test sets
    LabelEvaluator evaluator = new LabelEvaluator();

    logger.info("Evaluating on train set...");
    LabelEvaluation trainEval = evaluator.evaluate(model, trainSet);
    logger.log(Level.INFO, "Train Accuracy: {0}", trainEval.accuracy());
    logger.log(Level.INFO, "Train Confusion Matrix:\n{0}", trainEval.getConfusionMatrix());

    logger.info("Evaluating on test set...");
    LabelEvaluation testEval = evaluator.evaluate(model, testSet);
    logger.log(Level.INFO, "Test Accuracy: {0}", testEval.accuracy());
    logger.log(Level.INFO, "Test Confusion Matrix:\n{0}", testEval.getConfusionMatrix());
  }
}
