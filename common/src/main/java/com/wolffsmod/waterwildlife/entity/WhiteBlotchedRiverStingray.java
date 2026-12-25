package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** White-blotched river stingray, Leopold-Stechrochen, raie de Léopold. Lives in the Xingu and nowhere else. */
public class WhiteBlotchedRiverStingray extends WildFish
{
    public WhiteBlotchedRiverStingray(EntityType<? extends WhiteBlotchedRiverStingray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITE_BLOTCHED_RIVER_STINGRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.white_blotched_river_stingray.";
    }
}
