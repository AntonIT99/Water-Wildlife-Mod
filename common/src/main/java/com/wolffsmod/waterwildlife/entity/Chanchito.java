package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chanchito, Chanchito, chanchito. The cichlid that bears the winters of the pampas. */
public class Chanchito extends WildFish
{
    public Chanchito(EntityType<? extends Chanchito> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHANCHITO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chanchito.";
    }
}
