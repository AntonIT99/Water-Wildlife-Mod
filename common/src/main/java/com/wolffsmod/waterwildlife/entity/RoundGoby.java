package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Round goby, Schwarzmund-Grundel, gobie à taches noires. Sits between stones and mussels; males turn black to guard the eggs. */
public class RoundGoby extends WildFish
{
    public RoundGoby(EntityType<? extends RoundGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROUND_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.round_goby.";
    }
}
