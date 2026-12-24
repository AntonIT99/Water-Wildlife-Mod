package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Turbot, Steinbutt, turbot. Lies on sand and waits for fish; the one of the Black Sea is studded with bony knobs. */
public class Turbot extends WildFish
{
    public Turbot(EntityType<? extends Turbot> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TURBOT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.turbot.";
    }
}
