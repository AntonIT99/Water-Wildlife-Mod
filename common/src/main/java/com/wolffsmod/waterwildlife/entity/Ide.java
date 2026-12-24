package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ide, Aland, ide mélanote. A sturdy silver fish with red fins that patrols large lowland rivers. */
public class Ide extends WildFish
{
    public Ide(EntityType<? extends Ide> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.IDE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ide.";
    }
}
