package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Orca or killer whale, Schwertwal, orque. Black and white, the males with a sword-like fin. */
public class Orca extends WildFish
{
    public Orca(EntityType<? extends Orca> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ORCA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.orca.";
    }
}
