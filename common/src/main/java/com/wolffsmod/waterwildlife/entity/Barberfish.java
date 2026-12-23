package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Barberfish, Barbierfisch, poisson-barbier. A butterflyfish that cleans larger fish. */
public class Barberfish extends WildFish
{
    public Barberfish(EntityType<? extends Barberfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BARBERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.barberfish.";
    }
}
