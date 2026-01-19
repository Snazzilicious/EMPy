

len = 1.0;
scale = 0.04;

Point(1) = {len, len, 0.0, scale};
Point(2) = {len, -len, 0.0, scale};
Point(3) = {-len, len, 0.0, scale};
Point(4) = {-len, -len, 0.0, scale};

Line(5) = {1,2};
Line(6) = {2,4};
Line(7) = {4,3};
Line(8) = {3,1};

Curve Loop(1) = {5,6,7,8};


Surface(1) = {1};
