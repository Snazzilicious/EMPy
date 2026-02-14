

len = 1.0;
scale = 0.04;

Point(1) = {0.0, len, len, scale};
Point(2) = {-0.8*len, 0.0, len, scale};
Point(3) = {0.0, -len, len, scale};
Point(4) = {0.0, -len, -len, scale};
Point(5) = {-0.8*len, 0.0, -len, scale};
Point(6) = {0.0, len, -len, scale};

Line(7) = {2,5};

Line(8) = {1,2};
Line(9) = {2,3};
Line(10) = {3,4};
Line(11) = {4,5};
Line(12) = {5,6};
Line(13) = {6,1};

Curve Loop(1) = {8,7,12,13};
Curve Loop(2) = {9,10,11,-7};

Surface(1) = {1};
Surface(2) = {2};
