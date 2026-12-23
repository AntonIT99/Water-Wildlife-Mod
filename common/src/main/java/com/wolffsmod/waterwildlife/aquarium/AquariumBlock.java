package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.platform.HandledBlock;
import com.wolffsmod.waterwildlife.registry.WildlifeItems;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.context.BlockPlaceContext;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.LevelAccessor;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Mirror;
import net.minecraft.world.level.block.PipeBlock;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.StateDefinition;
import net.minecraft.world.level.block.state.properties.BooleanProperty;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;
import net.minecraft.world.level.pathfinder.PathComputationType;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.shapes.BooleanOp;
import net.minecraft.world.phys.shapes.CollisionContext;
import net.minecraft.world.phys.shapes.Shapes;
import net.minecraft.world.phys.shapes.VoxelShape;

import java.util.Map;

/**
 * One block of an aquarium. Blocks side by side join into one tank of any shape, with glass only on its outside. Where nothing
 * is joined above, the tank is open.
 */
public class AquariumBlock extends HandledBlock
{
    /** On which sides it is one with its neighbour. Both of them say so, always. */
    public static final Map<Direction, BooleanProperty> JOINED = PipeBlock.PROPERTY_BY_DIRECTION;
    public static final BooleanProperty FILLED = BooleanProperty.create("filled");
    public static final BooleanProperty LIT = BooleanProperty.create("lit");
    public static final int BRIGHTNESS = 14;
    /** Thickness of the glass, in sixteenths of a block. */
    public static final int GLASS = 1;
    /** How high the ground lies above the bottom, likewise. */
    public static final int GROUND = 2;

    private static final VoxelShape[] WALLS = walls();

    public AquariumBlock(Properties properties)
    {
        super(properties);
        BlockState state = this.stateDefinition.any().setValue(FILLED, false).setValue(LIT, false);
        for (BooleanProperty side : JOINED.values())
            state = state.setValue(side, false);
        registerDefaultState(state);
    }

    @Override
    protected void createBlockStateDefinition(StateDefinition.Builder<Block, BlockState> builder)
    {
        JOINED.values().forEach(builder::add);
        builder.add(FILLED, LIT);
    }

    public static boolean isJoined(BlockState state, Direction side)
    {
        return state.getValue(JOINED.get(side));
    }

    // ---- shape

    /** The walls for every set of joined sides, each a bit of the index. */
    private static VoxelShape[] walls()
    {
        VoxelShape[] shapes = new VoxelShape[1 << Direction.values().length];
        for (int joined = 0; joined < shapes.length; joined++)
        {
            VoxelShape shape = Shapes.empty();
            for (Direction side : Direction.values())
                // Nothing keeps anyone from climbing in from above.
                if (side != Direction.UP && (joined & 1 << side.ordinal()) == 0)
                    shape = Shapes.joinUnoptimized(shape, wall(side), BooleanOp.OR);
            shapes[joined] = shape.optimize();
        }
        return shapes;
    }

    private static VoxelShape wall(Direction side)
    {
        return switch (side)
        {
            case DOWN -> Block.box(0, 0, 0, 16, GROUND, 16);
            case UP -> Block.box(0, 16 - GLASS, 0, 16, 16, 16);
            case NORTH -> Block.box(0, 0, 0, 16, 16, GLASS);
            case SOUTH -> Block.box(0, 0, 16 - GLASS, 16, 16, 16);
            case WEST -> Block.box(0, 0, 0, GLASS, 16, 16);
            case EAST -> Block.box(16 - GLASS, 0, 0, 16, 16, 16);
        };
    }

    @Override
    public VoxelShape getShape(BlockState state, BlockGetter level, BlockPos pos, CollisionContext context)
    {
        // Whoever builds on needs its faces, not what lies behind the glass.
        return context.isHoldingItem(asItem()) || context.isHoldingItem(WildlifeItems.AQUARIUM_HATCH.get()) ? Shapes.block() : walls(state);
    }

    @Override
    public VoxelShape getCollisionShape(BlockState state, BlockGetter level, BlockPos pos, CollisionContext context)
    {
        return walls(state);
    }

    private static VoxelShape walls(BlockState state)
    {
        int joined = 0;
        for (Direction side : Direction.values())
            joined |= isJoined(state, side) ? 1 << side.ordinal() : 0;
        return WALLS[joined];
    }

    /** Whoever looks at something looks through the glass. */
    @Override
    public VoxelShape getVisualShape(BlockState state, BlockGetter level, BlockPos pos, CollisionContext context)
    {
        return Shapes.empty();
    }

    @Override
    public RenderShape getRenderShape(BlockState state)
    {
        return RenderShape.MODEL;
    }

    /** Glass and clear water darken nothing. Vanilla would take a level of light for every block of water. */
    @Override
    public boolean propagatesSkylightDown(BlockState state, BlockGetter level, BlockPos pos)
    {
        return true;
    }

    @Override
    public float getShadeBrightness(BlockState state, BlockGetter level, BlockPos pos)
    {
        return 1.0F;
    }

    // ---- water

    @Override
    public FluidState getFluidState(BlockState state)
    {
        return state.getValue(FILLED) ? Fluids.WATER.getSource(false) : Fluids.EMPTY.defaultFluidState();
    }

    @Override
    protected boolean isPassable(BlockState state, PathComputationType type)
    {
        return type == PathComputationType.WATER && state.getValue(FILLED);
    }

    // ---- joining

    @Override
    public BlockState getStateForPlacement(BlockPlaceContext context)
    {
        return context.isSecondaryUseActive() ? defaultBlockState() : joinedTo(context.getLevel(), context.getClickedPos());
    }

    /** What it would be here if it joined all its neighbours of the same kind. They follow by themselves. */
    public BlockState joinedTo(BlockGetter level, BlockPos pos)
    {
        BlockState state = defaultBlockState();
        for (Direction side : Direction.values())
        {
            BlockState neighbour = level.getBlockState(pos.relative(side));
            if (!neighbour.is(this))
                continue;
            state = state.setValue(JOINED.get(side), true);
            if (neighbour.getValue(FILLED))
                state = state.setValue(FILLED, true);
            if (neighbour.getValue(LIT))
                state = state.setValue(LIT, true);
        }
        return state;
    }

    @Override
    public BlockState updateShape(BlockState state, Direction side, BlockState neighbour, LevelAccessor level, BlockPos pos, BlockPos neighbourPos)
    {
        return state.setValue(JOINED.get(side), neighbour.is(this) && isJoined(neighbour, side.getOpposite()));
    }

    @Override
    public BlockState rotate(BlockState state, Rotation rotation)
    {
        BlockState turned = state;
        for (Direction side : Direction.Plane.HORIZONTAL)
            turned = turned.setValue(JOINED.get(rotation.rotate(side)), isJoined(state, side));
        return turned;
    }

    @Override
    public BlockState mirror(BlockState state, Mirror mirror)
    {
        BlockState mirrored = state;
        for (Direction side : Direction.Plane.HORIZONTAL)
            mirrored = mirrored.setValue(JOINED.get(mirror.mirror(side)), isJoined(state, side));
        return mirrored;
    }

    @Nullable
    @Override
    public BlockEntity newBlockEntity(BlockPos pos, BlockState state)
    {
        return new AquariumEntity(pos, state);
    }

    // ---- use

    @Override
    protected InteractionResult touch(BlockState state, Level level, BlockPos pos, Player player, InteractionHand hand, BlockHitResult hit)
    {
        return new TankHandling(state, level, pos, player, hand, hit).touch();
    }

    // ---- coming and going

    @Override
    public void onPlace(BlockState state, Level level, BlockPos pos, BlockState old, boolean moved)
    {
        super.onPlace(state, level, pos, old, moved);
        if (old.is(this) || level.isClientSide())
            return;
        // A dry tank that this block joins to a full one gets its water too.
        if (state.getValue(FILLED))
            Aquariums.set(level, pos, FILLED, true);
        if (state.getValue(LIT))
            Aquariums.set(level, pos, LIT, true);
        Aquariums.changed(level, pos);
    }

    @Override
    public void onRemove(BlockState state, Level level, BlockPos pos, BlockState next, boolean moved)
    {
        if (!next.is(this) && !level.isClientSide())
        {
            Aquariums.rescue(level, pos, state);
            if (level.getBlockEntity(pos) instanceof AquariumEntity content)
                for (ItemStack stack : content.contents())
                    popResource(level, pos, stack);
            Aquariums.changed(level, pos);
            for (Direction side : Direction.values())
                if (isJoined(state, side))
                    Aquariums.changed(level, pos.relative(side));
        }
        super.onRemove(state, level, pos, next, moved);
    }
}
