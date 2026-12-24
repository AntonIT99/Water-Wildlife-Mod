package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ocellate river stingray, Pfauenaugen-Stechrochen, raie d'eau douce ocellée. A stingray that never sees the sea. */
public class OcellateRiverStingray extends WildFish
{
    public OcellateRiverStingray(EntityType<? extends OcellateRiverStingray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OCELLATE_RIVER_STINGRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ocellate_river_stingray.";
    }
}
