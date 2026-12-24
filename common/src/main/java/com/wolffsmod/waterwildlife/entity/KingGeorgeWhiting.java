package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** King George whiting, König-Georg-Weißling, merlan du roi George. No relative of the whiting of Europe. */
public class KingGeorgeWhiting extends WildFish
{
    public KingGeorgeWhiting(EntityType<? extends KingGeorgeWhiting> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.KING_GEORGE_WHITING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.king_george_whiting.";
    }
}
