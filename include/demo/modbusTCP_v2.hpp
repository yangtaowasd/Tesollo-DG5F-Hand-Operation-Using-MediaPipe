#include <boost/asio.hpp>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <netinet/in.h>
#include <sys/socket.h>

class ModbusClient {
 public:
  explicit ModbusClient(const std::string& host, int port)
      : socket_(io_service_),
        host_(host),
        port_(port),
        transaction_id_(0) {
    setTimeout(200);
  }

  virtual ~ModbusClient() { disconnect(); }

  void setTimeout(int timeout_ms) {
    timeout_ms_ = timeout_ms;

    try {
      if (socket_.is_open()) {
        struct timeval tv;
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;

        setsockopt(socket_.native_handle(), SOL_SOCKET, SO_RCVTIMEO,
                   reinterpret_cast<const char*>(&tv), sizeof(tv));
        setsockopt(socket_.native_handle(), SOL_SOCKET, SO_SNDTIMEO,
                   reinterpret_cast<const char*>(&tv), sizeof(tv));
      }
    } catch (const std::exception& e) {
      std::cerr << "Error setting timeout: " << e.what() << std::endl;
    }
  }

  bool connect(int timeout_seconds = 5) {
    try {
      disconnect();

      boost::asio::ip::tcp::resolver resolver(io_service_);
      boost::system::error_code ec;

      auto endpoints =
          resolver.resolve(host_, std::to_string(port_), ec);

      if (ec) {
        std::cerr << "Resolver error: " << ec.message() << std::endl;
        return false;
      }

      socket_.open(boost::asio::ip::tcp::v4(), ec);
      if (ec) {
        std::cerr << "Socket open error: " << ec.message() << std::endl;
        return false;
      }

      boost::asio::connect(socket_, endpoints, ec);
      if (ec) {
        std::cerr << "Connection error: " << ec.message() << std::endl;
        socket_.close();
        return false;
      }

      setTimeout(timeout_seconds * 1000);

      std::cout << "Connected to " << host_ << ":" << port_ << std::endl;
      return true;
    } catch (const std::exception& e) {
      std::cerr << "Connection failed: " << e.what() << std::endl;
      return false;
    }
  }

  bool reconnect(int max_attempts = 3) {
    for (int i = 0; i < max_attempts; ++i) {
      std::cout << "Reconnection attempt " << (i + 1) << "/"
                << max_attempts << std::endl;

      disconnect();

      if (connect()) {
        return true;
      }

      std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    return false;
  }

  void disconnect() {
    if (socket_.is_open()) {
      boost::system::error_code ec;
      socket_.shutdown(boost::asio::ip::tcp::socket::shutdown_both, ec);
      socket_.close(ec);
    }
  }

  std::vector<int16_t> readHoldingRegisters(uint16_t start_address,
                                            uint16_t quantity) {
    try {
      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          0x00, 0x06,
          0x01,
          0x03,
          static_cast<uint8_t>(start_address >> 8),
          static_cast<uint8_t>(start_address & 0xFF),
          static_cast<uint8_t>(quantity >> 8),
          static_cast<uint8_t>(quantity & 0xFF)};

      boost::asio::write(socket_, boost::asio::buffer(request));

      auto response = readModbusResponse(current_transaction, 0x03, timeout_ms_);

      if (response.size() < 9) {
        throw std::runtime_error("Response too short");
      }

      uint8_t byte_count = response[8];
      if (byte_count != quantity * 2) {
        throw std::runtime_error("Incorrect byte count");
      }

      std::vector<int16_t> registers;
      registers.reserve(quantity);

      for (size_t i = 0; i < quantity; ++i) {
        int16_t value = static_cast<int16_t>(
            (static_cast<uint16_t>(response[9 + i * 2]) << 8) |
            static_cast<uint16_t>(response[10 + i * 2]));
        registers.push_back(value);
      }

      return registers;
    } catch (const std::exception& e) {
      std::cerr << "Error in readHoldingRegisters: "
                << e.what() << std::endl;
      throw;
    }
  }

  std::vector<int16_t> readInputRegisters(uint16_t start_address,
                                          uint16_t quantity,
                                          unsigned int timeout_ms = 200) {
    try {
      setTimeout(timeout_ms);

      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          0x00, 0x06,
          0x01,
          0x04,
          static_cast<uint8_t>(start_address >> 8),
          static_cast<uint8_t>(start_address & 0xFF),
          static_cast<uint8_t>(quantity >> 8),
          static_cast<uint8_t>(quantity & 0xFF)};

      boost::asio::write(socket_, boost::asio::buffer(request));

      auto response = readModbusResponse(current_transaction, 0x04, timeout_ms);

      if (response.size() < 9) {
        throw std::runtime_error("Response too short");
      }

      uint8_t byte_count = response[8];
      if (byte_count != quantity * 2) {
        throw std::runtime_error("Incorrect byte count");
      }

      std::vector<int16_t> registers;
      registers.reserve(quantity);

      for (size_t i = 0; i < quantity; ++i) {
        int16_t value = static_cast<int16_t>(
            (static_cast<uint16_t>(response[9 + i * 2]) << 8) |
            static_cast<uint16_t>(response[10 + i * 2]));
        registers.push_back(value);
      }

      return registers;
    } catch (const std::exception& e) {
      std::cerr << "Error in readInputRegisters: "
                << e.what() << std::endl;
      throw;
    }
  }

  void writeSingleCoil(uint16_t address, bool value) {
    try {
      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          0x00, 0x06,
          0x01,
          0x05,
          static_cast<uint8_t>(address >> 8),
          static_cast<uint8_t>(address & 0xFF),
          static_cast<uint8_t>(value ? 0xFF : 0x00),
          0x00};

      boost::asio::write(socket_, boost::asio::buffer(request));
      readModbusResponse(current_transaction, 0x05, timeout_ms_);
    } catch (const std::exception& e) {
      std::cerr << "Error in writeSingleCoil: "
                << e.what() << std::endl;
      throw;
    }
  }

  void writeMultiCoils(uint16_t address,
                       const std::vector<bool>& values) {
    try {
      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      size_t num_bytes = (values.size() + 7) / 8;
      std::vector<uint8_t> value_bytes(num_bytes, 0x00);

      for (size_t i = 0; i < values.size(); ++i) {
        if (values[i]) {
          value_bytes[i / 8] |= static_cast<uint8_t>(1 << (i % 8));
        }
      }

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          static_cast<uint8_t>((7 + num_bytes) >> 8),
          static_cast<uint8_t>((7 + num_bytes) & 0xFF),
          0x01,
          0x0F,
          static_cast<uint8_t>(address >> 8),
          static_cast<uint8_t>(address & 0xFF),
          static_cast<uint8_t>(values.size() >> 8),
          static_cast<uint8_t>(values.size() & 0xFF),
          static_cast<uint8_t>(num_bytes)};

      request.insert(request.end(), value_bytes.begin(), value_bytes.end());

      boost::asio::write(socket_, boost::asio::buffer(request));
      readModbusResponse(current_transaction, 0x0F, timeout_ms_);
    } catch (const std::exception& e) {
      std::cerr << "Error in writeMultiCoils: "
                << e.what() << std::endl;
      throw;
    }
  }

  void writeSingleRegister(uint16_t address, uint16_t value) {
    try {
      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          0x00, 0x06,
          0x01,
          0x06,
          static_cast<uint8_t>(address >> 8),
          static_cast<uint8_t>(address & 0xFF),
          static_cast<uint8_t>(value >> 8),
          static_cast<uint8_t>(value & 0xFF)};

      boost::asio::write(socket_, boost::asio::buffer(request));
      readModbusResponse(current_transaction, 0x06, timeout_ms_);
    } catch (const std::exception& e) {
      std::cerr << "Error in writeSingleRegister: "
                << e.what() << std::endl;
      throw;
    }
  }

  void writeMultiRegisters(uint16_t address,
                           const std::vector<uint16_t>& values) {
    try {
      std::lock_guard<std::mutex> lock(mutex_);

      uint16_t current_transaction = transaction_id_++;

      size_t values_bytes = values.size() * 2;

      std::vector<uint8_t> request = {
          static_cast<uint8_t>(current_transaction >> 8),
          static_cast<uint8_t>(current_transaction & 0xFF),
          0x00, 0x00,
          static_cast<uint8_t>((7 + values_bytes) >> 8),
          static_cast<uint8_t>((7 + values_bytes) & 0xFF),
          0x01,
          0x10,
          static_cast<uint8_t>(address >> 8),
          static_cast<uint8_t>(address & 0xFF),
          static_cast<uint8_t>(values.size() >> 8),
          static_cast<uint8_t>(values.size() & 0xFF),
          static_cast<uint8_t>(values_bytes)};

      for (const auto& value : values) {
        request.push_back(static_cast<uint8_t>(value >> 8));
        request.push_back(static_cast<uint8_t>(value & 0xFF));
      }

      boost::asio::write(socket_, boost::asio::buffer(request));
      readModbusResponse(current_transaction, 0x10, timeout_ms_);
    } catch (const std::exception& e) {
      std::cerr << "Error in writeMultiRegisters: "
                << e.what() << std::endl;
      throw;
    }
  }

  bool isConnected() const {
    return socket_.is_open();
  }

  void clearBuffers() {
    // 不建议在 Modbus TCP 通信中主动清 socket buffer。
    // 保留这个函数只是为了不改变外部接口。
    // 如果强行清，会导致 Transaction ID 和响应错位。
  }

 private:
  boost::asio::io_service io_service_;
  boost::asio::ip::tcp::socket socket_;

  std::string host_;
  uint16_t port_;

  std::atomic<uint16_t> transaction_id_;
  std::mutex mutex_;

  int timeout_ms_ = 200;

 private:
  void readExact(uint8_t* data, size_t size, unsigned int timeout_ms) {
    size_t total_read = 0;

    auto start_time = std::chrono::steady_clock::now();

    while (total_read < size) {
      auto now = std::chrono::steady_clock::now();
      auto elapsed =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              now - start_time)
              .count();

      if (elapsed > timeout_ms) {
        throw std::runtime_error("Read timeout");
      }

      boost::system::error_code ec;

      size_t bytes_read = socket_.read_some(
          boost::asio::buffer(data + total_read, size - total_read), ec);

      if (ec) {
        if (ec == boost::asio::error::would_block ||
            ec == boost::asio::error::try_again) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }

        throw std::runtime_error("Socket read error: " + ec.message());
      }

      if (bytes_read == 0) {
        throw std::runtime_error("Connection closed during read");
      }

      total_read += bytes_read;
    }
  }

  std::vector<uint8_t> readModbusResponse(uint16_t expected_transaction,
                                          uint8_t expected_function,
                                          unsigned int timeout_ms) {
    std::vector<uint8_t> header(7);

    readExact(header.data(), header.size(), timeout_ms);

    uint16_t received_transaction =
        (static_cast<uint16_t>(header[0]) << 8) |
        static_cast<uint16_t>(header[1]);

    if (received_transaction != expected_transaction) {
      throw std::runtime_error(
          "Transaction ID mismatch. Expected: " +
          std::to_string(expected_transaction) +
          ", Got: " +
          std::to_string(received_transaction));
    }

    uint16_t protocol_id =
        (static_cast<uint16_t>(header[2]) << 8) |
        static_cast<uint16_t>(header[3]);

    if (protocol_id != 0x0000) {
      throw std::runtime_error("Invalid protocol ID");
    }

    uint16_t length =
        (static_cast<uint16_t>(header[4]) << 8) |
        static_cast<uint16_t>(header[5]);

    if (length < 2) {
      throw std::runtime_error("Invalid MBAP length");
    }

    // header[6] 已经是 Unit ID，所以剩下 length - 1 字节
    std::vector<uint8_t> body(length - 1);

    readExact(body.data(), body.size(), timeout_ms);

    std::vector<uint8_t> response;
    response.reserve(header.size() + body.size());

    response.insert(response.end(), header.begin(), header.end());
    response.insert(response.end(), body.begin(), body.end());

    uint8_t function_code = response[7];

    if (function_code == static_cast<uint8_t>(expected_function | 0x80)) {
      if (response.size() >= 9) {
        handleModbusException(response[8]);
      } else {
        throw std::runtime_error("Modbus exception received");
      }
    }

    if (function_code != expected_function) {
      throw std::runtime_error(
          "Invalid function code. Expected: " +
          std::to_string(expected_function) +
          ", Got: " +
          std::to_string(function_code));
    }

    return response;
  }

  void handleModbusException(uint8_t exception_code) {
    std::string error;

    switch (exception_code) {
      case 0x01:
        error = "Illegal function";
        break;
      case 0x02:
        error = "Illegal data address";
        break;
      case 0x03:
        error = "Illegal data value";
        break;
      case 0x04:
        error = "Slave device failure";
        break;
      case 0x05:
        error = "Acknowledge";
        break;
      case 0x06:
        error = "Slave device busy";
        break;
      case 0x08:
        error = "Memory parity error";
        break;
      case 0x0A:
        error = "Gateway path unavailable";
        break;
      case 0x0B:
        error = "Gateway target device failed to respond";
        break;
      default:
        error = "Unknown error";
        break;
    }

    throw std::runtime_error("Modbus exception: " + error);
  }
};