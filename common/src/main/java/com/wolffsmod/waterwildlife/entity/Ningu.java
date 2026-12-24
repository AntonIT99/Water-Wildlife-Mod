package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ningu, Ningu, ningu. Climbs the rivers of Lake Victoria with the rains. */
public class Ningu extends WildFish
{
    public Ningu(EntityType<? extends Ningu> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NINGU;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ningu.";
    }
}
