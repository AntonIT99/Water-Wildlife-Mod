package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pollack, Pollack, lieu jaune. Hunts above kelp and wrecks. */
public class Pollack extends WildFish
{
    public Pollack(EntityType<? extends Pollack> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.POLLACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pollack.";
    }
}
