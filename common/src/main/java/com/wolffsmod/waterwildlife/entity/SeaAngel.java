package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Sea angel, Seeengel, clione. A snail without a shell that flies through icy water. */
public class SeaAngel extends WildJellyfish
{
    public SeaAngel(EntityType<? extends SeaAngel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SEA_ANGEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.sea_angel.";
    }
}
