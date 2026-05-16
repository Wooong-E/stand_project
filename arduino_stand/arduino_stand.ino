#include <Servo.h>

const int N20_A = 5;
const int N20_B = 6;
const int STEP_PIN = 2;
const int DIR_PIN = 3;
const int SERVO_PIN = 9;
Servo tiltServo;

float currentPanAngle = 0;
float targetPanAngle = 0;
const int PAN_LIMIT = 45;
const float STEPS_PER_DEGREE = 200.0 / 360.0;

unsigned long servoStartTime = 0;
bool isServoMoving = false;

String inputString = "";
bool stringComplete = false;

void setup() {
  Serial.begin(115200);
  pinMode(N20_A, OUTPUT);
  pinMode(N20_B, OUTPUT);
  digitalWrite(N20_A, LOW);
  digitalWrite(N20_B, LOW);
  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  tiltServo.attach(SERVO_PIN);
  tiltServo.write(90);
  inputString.reserve(200);
}

void loop() {
  if (stringComplete) {
    parseCommand(inputString);
    inputString = "";
    stringComplete = false;
  }
  updateStepper();
  checkServoStop();
}

void moveN20(int direction) {
  if (direction > 0) {
    digitalWrite(N20_A, HIGH);
    digitalWrite(N20_B, LOW);
  } else if (direction < 0) {
    digitalWrite(N20_A, LOW);
    digitalWrite(N20_B, HIGH);
  } else {
    digitalWrite(N20_A, LOW);
    digitalWrite(N20_B, LOW);
  }
}

void updateStepper() {
  if (abs(targetPanAngle - currentPanAngle) > 0.5) {
    int direction = (targetPanAngle > currentPanAngle) ? HIGH : LOW;
    digitalWrite(DIR_PIN, direction);
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(800);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(800);
    if (direction == HIGH) currentPanAngle += (1.0 / STEPS_PER_DEGREE);
    else currentPanAngle -= (1.0 / STEPS_PER_DEGREE);
  }
}

void startPulseServo(int direction) {
  if (direction > 0) tiltServo.write(120);
  else if (direction < 0) tiltServo.write(60);
  servoStartTime = millis();
  isServoMoving = true;
}

void checkServoStop() {
  if (isServoMoving && (millis() - servoStartTime >= 150)) {
    tiltServo.write(90);
    isServoMoving = false;
  }
}

void serialEvent() {
  while (Serial.available()) {
    char inChar = (char)Serial.read();
    if (inChar == '>') {
      stringComplete = true;
    } else if (inChar != '<') {
      inputString += inChar;
    }
  }
}

void parseCommand(String cmd) {
  int commaIndex = cmd.indexOf(',');
  if (commaIndex == -1) return;
  char type = cmd.charAt(0);
  int value = cmd.substring(commaIndex + 1).toInt();

  switch (type) {
    case 'H': moveN20(value); break;
    case 'R': targetPanAngle = constrain(value, -PAN_LIMIT, PAN_LIMIT); break;
    case 'T': startPulseServo(value); break;
    case 'S': 
      digitalWrite(N20_A, LOW);
      digitalWrite(N20_B, LOW);
      targetPanAngle = currentPanAngle;
      tiltServo.write(90);
      break;
  }
}
