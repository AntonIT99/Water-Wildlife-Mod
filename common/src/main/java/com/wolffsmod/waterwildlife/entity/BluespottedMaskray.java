package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluespotted maskray, Blaupunkt-Maskenrochen, pastenague masquée. Lies buried in the sand beside the reef. */
public class BluespottedMaskray extends WildFish
{
    public BluespottedMaskray(EntityType<? extends BluespottedMaskray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUESPOTTED_MASKRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluespotted_maskray.";
    }
}
