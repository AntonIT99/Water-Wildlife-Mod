package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake char, Seesaibling, omble chevalier. Lives deep down in cold mountain lakes. */
public class LakeChar extends WildFish
{
    public LakeChar(EntityType<? extends LakeChar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_CHAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_char.";
    }
}
