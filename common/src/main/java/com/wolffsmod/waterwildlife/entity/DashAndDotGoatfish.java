package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dash-and-dot goatfish, Strichpunkt-Meerbarbe, rouget-barbet barberin. */
public class DashAndDotGoatfish extends WildFish
{
    public DashAndDotGoatfish(EntityType<? extends DashAndDotGoatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DASH_AND_DOT_GOATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dash_and_dot_goatfish.";
    }
}
