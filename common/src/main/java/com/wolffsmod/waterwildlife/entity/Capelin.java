package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Capelin, Lodde, capelan. Its shoals feed cod, whales and seabirds in the icy north. */
public class Capelin extends WildFish
{
    public Capelin(EntityType<? extends Capelin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CAPELIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.capelin.";
    }
}
