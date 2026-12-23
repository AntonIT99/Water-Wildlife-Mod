package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Queen angelfish, Königin-Engelfisch, poisson-ange royal. Wears a crown of blue rings on its forehead. */
public class QueenAngelfish extends WildFish
{
    public QueenAngelfish(EntityType<? extends QueenAngelfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.QUEEN_ANGELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.queen_angelfish.";
    }
}
