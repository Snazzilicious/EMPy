function [Ares,Bres] = ACAP(M,k)

[m,n] = size(M);

Mcopy = M;

Ares = zeros(m,k);
Bres = zeros(n,k);


validRows = 1:m ;
validCols = 1:n ;


for it=1:k

    % pick reference row and column
    randInd = randi( length(validCols) );
    jref = validCols(randInd);
    [val,iref] = min( abs( Mcopy(validRows,jref) ) );
    iref = validRows(iref);
    
    [vala, istar] = max( abs( Mcopy(:,jref) ) );
    [valb, jstar] = max( abs( Mcopy(iref,:) ) );


    if ( abs(vala) > abs(valb) )
        b = Mcopy(istar,:);
        [val, jstar] = max( abs( b ) );
        a = Mcopy(:,jstar)/Mcopy(istar,jstar);
    else
        a = Mcopy(:,jstar);
        [val, istar] = max( abs( a ) );
        b = Mcopy(istar,:)/Mcopy(istar,jstar);
    end
    
    % delete the used pivot vectors from list of available
    validRows( validRows == istar ) = [];
    validCols( validCols == jstar ) = [];
    
    Ares(:,it) = a;
    Bres(:,it) = b';
    
    Mcopy = Mcopy - a*b; % this full step is not necessary
    
end




end
