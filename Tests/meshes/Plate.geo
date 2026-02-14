

len = 1.0;
scale = 0.04;

Point(1) = {0.0, len, len, scale};
Point(2) = {0.0, len, -len, scale};
Point(3) = {0.0, -len, len, scale};
Point(4) = {0.0, -len, -len, scale};

Line(5) = {1,2};
Line(6) = {2,4};
Line(7) = {4,3};
Line(8) = {3,1};

Curve Loop(1) = {-5,-8,-7,-6};


Surface(1) = {1};
