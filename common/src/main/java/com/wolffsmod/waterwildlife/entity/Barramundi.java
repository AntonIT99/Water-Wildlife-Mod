package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Barramundi in all three languages. Waits in the cover of tropical rivers and coasts. */
public class Barramundi extends WildFish
{
    public Barramundi(EntityType<? extends Barramundi> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BARRAMUNDI;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.barramundi.";
    }
}
